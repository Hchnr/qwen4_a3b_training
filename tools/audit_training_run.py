"""Audit completed P8 coverage or weighted traces without training dependencies."""

import argparse
import hashlib
import json
import math
import re
import tomllib
from collections import Counter
from pathlib import Path

from qwen4_train.data.schedule import SourceSchedule


_TRACE = re.compile(r"dp_rank_(\d{5,})\.jsonl\Z")
_KEY = re.compile(r"[0-9a-f]{64}\Z")


def _int(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _nonnegative(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return value


def _source_schedule(data, manifest):
    # A byte-identical copy of the recipe suffices for replaying its weighted slots.
    contents = manifest.read_bytes()
    if hashlib.sha256(contents).hexdigest() != data["manifest_sha256"]:
        raise ValueError("manifest TOML SHA-256 differs from the training snapshot")
    entries = tomllib.loads(contents.decode())["dataloader_train"]["datasets"]
    pairs = [[entry["path"], entry["ratio"]] for entry in entries]
    digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    if digest != data["ordered_pairs_sha256"]:
        raise ValueError("ordered catalog/ratio SHA-256 differs from the training snapshot")
    ratios = [_int(ratio, "source ratio", 1) for _, ratio in pairs]
    if len(ratios) != data["expected_sources"] or sum(ratios) != data["expected_ratio_sum"]:
        raise ValueError("manifest source count or ratio total differs from the training snapshot")
    return SourceSchedule(ratios, seed=data["seed"], mode=data["mode"])


def _validate_batch(record, rank, slot, source, ga, coverage):
    if not isinstance(record, dict):
        raise ValueError("microbatch record must be an object")
    iteration = slot // ga + 1
    for field, expected in (("rank", rank), ("global_id", slot), ("source", source), ("iteration", iteration),
                            ("optimizer_step", iteration), ("vision_forwards", ga)):
        if _int(record[field], field) != expected:
            raise ValueError(f"{field} must be {expected}, found {record[field]}")
    if not isinstance(record["key"], str) or _KEY.fullmatch(record["key"]) is None:
        raise ValueError("missing SHA-256 window key")
    cameras = record["camera_valid"]
    if not isinstance(cameras, list) or not all(type(valid) is bool for valid in cameras) or not any(cameras):
        raise ValueError("microbatch has no verified camera observation")
    grid = record["grid"]
    if not isinstance(grid, list) or not grid or any(
        not isinstance(thw, list) or len(thw) != 3 or any(type(dim) is not int or dim <= 0 for dim in thw)
        for thw in grid
    ):
        raise ValueError("expected a nonempty positive vision grid")
    _int(record["state_dims"], "state_dims")
    rows = _int(record["action_rows"], "action_rows", 1)
    scalars = _int(record["action_scalars"], "action_scalars", 1)
    answer = _int(record["supervised_tokens"], "supervised_tokens", 1)
    vision = _int(record["vision_tokens"], "vision_tokens", 1)
    if scalars < rows or _int(record["sequence_length"], "sequence_length", 1) < answer + vision:
        raise ValueError("inconsistent action or token counts")
    _nonnegative(record["loss"], "loss")
    _nonnegative(record["grad_norm"], "grad_norm")
    lr = _nonnegative(record["lr"], "lr")
    if coverage and lr == 0:
        raise ValueError("coverage requires a nonzero learning rate")
    skips = record["skips"]
    if (not isinstance(skips, list) or any(not isinstance(skip, dict)
            or not isinstance(skip.get("reason"), str) or not skip["reason"] for skip in skips)):
        raise ValueError("skip records require a reason")
    if "local_loss_sum" in record or "local_loss_tokens" in record:
        if _int(record.get("local_loss_tokens"), "local_loss_tokens", 1) != answer:
            raise ValueError("local CE denominator differs from supervised_tokens")
        _nonnegative(record.get("local_loss_sum"), "local_loss_sum")


def _read_batches(run, schedule, dp_size, ga, coverage):
    traces = {}
    for path in sorted((run / "trace").glob("dp_rank_*.jsonl")):
        match = _TRACE.fullmatch(path.name)
        if match is None or int(match[1]) in traces:
            raise ValueError(f"invalid or duplicate DP rank trace {path}")
        traces[int(match[1])] = path
    if set(traces) != set(range(dp_size)):
        raise ValueError(f"expected DP ranks 0 through {dp_size - 1}, found {sorted(traces)}")

    window_keys = [set() for _ in schedule]
    per_rank = []
    for rank, path in sorted(traces.items()):
        records = []
        with path.open(encoding="utf-8") as stream:
            for slot, line in enumerate(stream):
                if slot >= len(schedule):
                    raise ValueError(f"{path}: contains more than {len(schedule)} microbatches")
                try:
                    record = json.loads(line)
                    _validate_batch(record, rank, slot, schedule[slot], ga, coverage)
                    key = record["key"]
                    if key in window_keys[slot]:
                        raise ValueError("duplicate window key across ranks in the same slot")
                    window_keys[slot].add(key)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{path}:{slot + 1}: {exc}") from exc
                records.append(record)
        if len(records) != len(schedule):
            raise ValueError(f"{path}: expected {len(schedule)} microbatches, found {len(records)}")
        per_rank.append(records)
    return per_rank


def _summarize(records, slots, dp_size, local_ce):
    skips = Counter(skip["reason"] for record in records for skip in record["skips"])
    answers = sum(record["supervised_tokens"] for record in records)
    physical = sum(record["sequence_length"] for record in records)
    loss_sum = math.fsum(record["local_loss_sum"] for record in records) if local_ce else None
    return {
        "scheduled_slots": slots,
        "scheduled_microbatches": slots * dp_size,
        "observed_candidate_attempts": len(records) + skips.total(),
        "skipped_candidates": skips.total(),
        "skip_reasons": dict(sorted(skips.items())),
        "delivered_and_committed_questions": len(records),
        "action_rows": sum(record["action_rows"] for record in records),
        "action_scalars": sum(record["action_scalars"] for record in records),
        "state_absent_questions": sum(record["state_dims"] == 0 for record in records),
        "supervised_tokens": answers,
        "physical_tokens": physical,
        "vision_tokens": sum(record["vision_tokens"] for record in records),
        "supervision_fraction": answers / physical if physical else None,
        "local_ce_sum": loss_sum,
        "local_ce_tokens": answers if local_ce else None,
        "answer_ce": loss_sum / answers if local_ce and answers else None,
    }


def audit_training_run(run: Path, *, manifest: Path | None = None):
    snapshot = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    settings = snapshot["settings"]
    data, train, parallel = (settings[name] for name in ("data", "train", "parallel"))
    mode = data["mode"]
    if mode not in ("coverage", "weighted"):
        raise ValueError("P8 trace audit requires a coverage or weighted run")
    world = _int(snapshot["world_size"], "world_size", 1)
    ga = _int(snapshot["gradient_accumulation"], "gradient_accumulation", 1)
    dimensions = math.prod(_int(parallel[name], name, 1) for name in ("tp", "pp", "cp"))
    dp_size, remainder = divmod(world, dimensions)
    mbs = _int(train["micro_batch_size"], "micro_batch_size", 1)
    gbs = _int(train["global_batch_size"], "global_batch_size", 1)
    if remainder or mbs != 1 or gbs != dp_size * ga:
        raise ValueError("snapshot has inconsistent ordinary DP, MBS or gradient accumulation")
    steps = _int(train["train_iters"], "train_iters", 1)
    schedule = _source_schedule(data, manifest if manifest is not None else Path(data["manifest_toml"]))
    if mode == "coverage" and (ga != 1 or steps != len(schedule.ratios)):
        raise ValueError("coverage requires one optimizer update per source with GA=1")
    sources = [schedule.source_at(slot) for slot in range(steps * ga)]
    per_rank = _read_batches(run, sources, dp_size, ga, mode == "coverage")
    records = [record for rank_records in per_rank for record in rank_records]
    if len({"local_loss_sum" in record for record in records}) != 1:
        raise ValueError("rank-local CE fields are present for only part of the run")
    local_ce = "local_loss_sum" in records[0]
    grouped = [[] for _ in schedule.ratios]
    by_step = [[] for _ in range(steps)]
    for record in records:
        grouped[record["source"]].append(record)
        by_step[record["iteration"] - 1].append(record)
    ce_gaps = []
    for step, microbatches in enumerate(by_step, start=1):
        if len({(row["loss"], row["lr"]) for row in microbatches}) != 1:
            raise ValueError(f"iteration {step} has inconsistent step loss or learning rate")
        if local_ce:
            ce_sum = math.fsum(row["local_loss_sum"] for row in microbatches)
            tokens = sum(row["local_loss_tokens"] for row in microbatches)
            ce_gaps.append(abs(ce_sum / tokens - microbatches[0]["loss"]))
    counts = Counter(sources)
    report = {
        "status": "PASS",
        "scope": "Committed microbatch traces and candidate outcomes recorded on those microbatches",
        "mode": mode,
        "manifest_toml_sha256": data["manifest_sha256"],
        "ordered_pairs_sha256": data["ordered_pairs_sha256"],
        "optimizer_updates": steps,
        "ordinary_dp_size": dp_size,
        "gradient_accumulation": ga,
        "observed_sources": sorted(counts),
        "source_by_slot": sources,
        "rank_local_ce_available": local_ce,
        "max_reconstructed_step_ce_abs_error": max(ce_gaps, default=None),
        "totals": _summarize(records, len(sources), dp_size, local_ce),
        "per_source": {str(source): _summarize(rows, counts[source], dp_size, local_ce)
                       for source, rows in enumerate(grouped)},
    }
    if mode == "coverage":
        fields = ("rank", "key", "grid", "camera_valid", "media_delta_s", "state_dims", "supervised_tokens",
                  "action_rows", "action_scalars", "vision_forwards", "lr", "loss", "local_loss_sum",
                  "local_loss_tokens", "grad_norm", "parameter_probes")
        matrix = []
        for slot, source in enumerate(sources):
            rank_records = [rank[slot] for rank in per_rank]
            evidence = [{field: record[field] for field in fields if field in record} for record in rank_records]
            matrix.append({"source": source, "global_id": slot, "ranks": evidence})
        report["coverage_matrix"] = matrix
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run directory containing run_config.json and trace/")
    parser.add_argument("--out", type=Path, required=True, help="path to the audit JSON report")
    parser.add_argument("--manifest", type=Path, help="byte-identical copy of the training recipe TOML")
    args = parser.parse_args()
    try:
        report = audit_training_run(args.run, manifest=args.manifest)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        report = {"status": "FAIL", "error": str(exc)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['status']} {args.out}")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
