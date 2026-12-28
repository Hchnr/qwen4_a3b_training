"""Audit a TE-overlay 16K run against the exact same-node BF16 reference.

This is a preliminary step/loss check and provenance audit. It cannot prove
full-model per-parameter gradient equivalence or long-term convergence.
"""
import argparse
import json
import math
import re
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def relative_ok(a, b, tolerance=0.015):
    return abs(a - b) <= tolerance * abs(b) + 1e-8


def check(reference, candidate, capture_dir, overlay):
    reference, candidate = Path(reference), Path(candidate)
    capture_dir, overlay = Path(capture_dir).resolve(strict=True), Path(overlay).resolve(strict=True)
    for path in (reference, candidate):
        if (path / "supervisor.exit").read_text().strip() != "0":
            raise ValueError(f"run failed or incomplete: {path}")
        if read(path / "integrity.json")["status"] != "PASS":
            raise ValueError(f"integrity audit failed: {path}")
    before, after = read(reference / "audit.json"), read(candidate / "audit.json")
    reference_run, candidate_run = read(reference / "run_config.json"), read(candidate / "run_config.json")
    if reference_run["settings"] != candidate_run["settings"]:
        raise ValueError("resolved training settings differ from same-node baseline")
    if before["code"] != after["code"] or before["trace_sha256"] != after["trace_sha256"]:
        raise ValueError("source or fixed-pack content differs from baseline")
    if before["slots"] != 768 or after["slots"] != 768:
        raise ValueError("expected 24 updates, DP8, GA4 and exactly 768 microbatches")
    if not math.isclose(before["flops_tf"], after["flops_tf"], rel_tol=1e-12, abs_tol=1e-6):
        raise ValueError("per-trace steady useful FLOPs differ from baseline")
    cfg = candidate_run["settings"]["train"]
    if cfg["precision"] != "bf16" or cfg["fp8"] is not None or cfg["optimizer_cpu_offload"]:
        raise ValueError("only GPU-optimizer BF16 without FP8 is allowed")
    if not cfg["compile"] or not cfg["compile_static"] or candidate_run["gradient_accumulation"] != 4:
        raise ValueError("expected static compiled GA4 training")
    for name in ("loss", "grad"):
        if len(before[name]) != 24 or len(after[name]) != 24:
            raise ValueError(f"incomplete {name} trajectory")
        if not all(math.isfinite(x) for x in before[name] + after[name]):
            raise ValueError(f"non-finite {name}")
        if not relative_ok(after[name][0], before[name][0]):
            raise ValueError(f"first-step {name} differs from reference by more than 1.5%")
    text = (candidate / "train.log").read_text(errors="replace")
    skipped = [int(x) for x in re.findall(r"number of skipped iterations:\s*(\d+)", text)]
    nan = [int(x) for x in re.findall(r"number of nan iterations:\s*(\d+)", text)]
    if len(skipped) != 24 or len(nan) != 24 or any(skipped) or any(nan):
        raise ValueError("missing or nonzero skipped/non-finite iteration counters")
    ranks = []
    for rank in range(8):
        p = capture_dir / f"rank{rank:02d}.json"
        data = read(p)
        if data["rank"] != rank or not Path(data["te_file"]).resolve().is_relative_to(overlay):
            raise ValueError(f"rank {rank} did not import the certified TE overlay")
        if data["custom_op_sha256"] != "ecc500b0a873ac654a2834fb110fd2260b96db998f7965f395bd30c2cc9cd5b3":
            raise ValueError(f"rank {rank} TE source hash differs")
        if (data["torch_distribution"] != candidate_run["packages"]["torch"]
                or data["te_distribution"] != candidate_run["packages"]["transformer-engine"]):
            raise ValueError(f"rank {rank} package versions differ from the training snapshot")
        if (not data["linear_registered"] or data["capture"]["te_linear_nodes"] <= 0
                or data["capture"]["compile_fx_calls"] <= 0):
            raise ValueError(f"rank {rank} captured no real TE Linear custom op")
        trace = [json.loads(line) for line in (candidate / "trace" / f"dp_rank_{rank:05d}.jsonl").open()]
        reftrace = [json.loads(line) for line in (reference / "trace" / f"dp_rank_{rank:05d}.jsonl").open()]
        if len(trace) != 96 or len(reftrace) != 96:
            raise ValueError(f"rank {rank} has an incomplete GA4 trace")
        warmup_graphs = max(item.get("dynamo_counters", {}).get("unique_graphs", 0)
                            for item in trace if item["iteration"] <= 4)
        final_graphs = max(item.get("dynamo_counters", {}).get("unique_graphs", 0) for item in trace)
        ranks.append({"rank": rank, "te_linear_nodes": data["capture"]["te_linear_nodes"],
                      "compile_fx_calls": data["capture"]["compile_fx_calls"], "graph_breaks": data["graph_breaks"],
                      "reference_trace_graph_breaks": reftrace[-1].get("dynamo_counters", {}).get("graph_breaks", 0),
                      "candidate_trace_graph_breaks": trace[-1].get("dynamo_counters", {}).get("graph_breaks", 0),
                      "timed_new_graphs": final_graphs - warmup_graphs,
                      "reference_allocation_retries": max(item.get("cuda_alloc_retries", 0) or 0 for item in reftrace),
                      "allocation_retries": max(item.get("cuda_alloc_retries", 0) or 0 for item in trace),
                      "ooms": max(item.get("cuda_ooms", 0) or 0 for item in trace)})
        if ranks[-1]["ooms"]:
            raise ValueError(f"rank {rank} recorded OOM")
    return {"status": "PRELIMINARY_PASS", "scope": "fixed-pack 24-step provenance, TE FX capture and first-step loss/grad norm",
            "limitations": "not full-model per-parameter gradient equivalence or convergence",
            "reference_mfu": before["mfu"], "candidate_mfu": after["mfu"],
            "reference_seconds": before["seconds"], "candidate_seconds": after["seconds"],
            "steady_useful_tflops": after["flops_tf"], "nonpadding_tokens_per_second": after["nonpad_s"],
            "first_loss_reference": before["loss"][0], "first_loss_candidate": after["loss"][0],
            "first_grad_reference": before["grad"][0], "first_grad_candidate": after["grad"][0],
            "max_loss_abs_difference": max(abs(a - b) for a, b in zip(before["loss"], after["loss"], strict=True)),
            "max_grad_abs_difference": max(abs(a - b) for a, b in zip(before["grad"], after["grad"], strict=True)),
            "ranks": ranks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--capture-dir", required=True)
    p.add_argument("--overlay", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = check(args.reference, args.candidate, args.capture_dir, args.overlay)
    if args.out.exists():
        raise ValueError("refusing to overwrite a previous TE probe audit")
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
