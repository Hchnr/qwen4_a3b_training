"""Fail-closed, full-tensor comparison of independently run TE margin lanes."""
import argparse
import json
from pathlib import Path

import torch


def expected_names():
    names = set()
    for case in ("gdn_in", "ffn_up", "ffn_down"):
        names.add(f"{case}-initial-weight.pt")
        for step in range(3):
            for mb in range(4):
                for field in ("output", "input-grad"):
                    names.add(f"{case}-s{step}-m{mb}-{field}.pt")
            for field in ("weight-grad", "weight", "master", "exp_avg", "exp_avg_sq"):
                names.add(f"{case}-s{step}-{field}.pt")
    return names


def compare_file(a, b, expected=None):
    x = torch.load(a, map_location="cpu", weights_only=True, mmap=True)
    y = torch.load(b, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise ValueError("non-tensor in parity artifact")
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("shape or dtype differs")
    if expected is not None and (tuple(x.shape), x.dtype) != expected:
        raise ValueError(f"unexpected tensor shape/dtype in {a}")
    x, y = x.reshape(-1), y.reshape(-1)
    count = 0
    max_abs = squared = base_squared = 0.0
    for start in range(0, x.numel(), 4_000_000):
        aa, bb = x[start:start + 4_000_000], y[start:start + 4_000_000]
        if not torch.isfinite(aa).all() or not torch.isfinite(bb).all():
            raise ValueError("non-finite tensor")
        if not torch.equal(aa, bb):
            delta = aa.float() - bb.float()
            count += (aa != bb).sum().item()
            max_abs = max(max_abs, delta.abs().max().item())
            squared += torch.sum(delta.double().square()).item()
    if count:
        for start in range(0, x.numel(), 4_000_000):
            base_squared += torch.sum(x[start:start + 4_000_000].double().square()).item()
    return {"different_elements": count, "max_abs": max_abs,
            "relative_l2": (squared / max(base_squared, 1e-300)) ** 0.5}


def expected_tensor(name):
    case, suffix = name.split("-", 1)
    in_features, out_features = {"gdn_in": (4096, 12352), "ffn_up": (4096, 24576),
                                 "ffn_down": (12288, 4096)}[case]
    if suffix.endswith("-output.pt"):
        return (16128, out_features), torch.bfloat16
    if suffix.endswith("-input-grad.pt"):
        return (16128, in_features), torch.bfloat16
    dtype = torch.float32 if suffix.endswith(("-master.pt", "-exp_avg.pt", "-exp_avg_sq.pt")) else torch.bfloat16
    return (out_features // 2, in_features), dtype


def manifest(root, lane, rank):
    d = root / lane / f"rank-{rank:02d}"
    m = json.loads((d / "complete.json").read_text())
    if (m["lane"], m["rank"], m["world_size"], m["rows"], m["steps"], m["microbatches"]) != (lane, rank, 2, 16128, 3, 4):
        raise ValueError("invalid lane geometry or rank")
    if m["margin"] != ("8" if lane == "margin8" else None):
        raise ValueError("baseline env must be unset, margin lane must be 8")
    if {p.name for p in d.glob("*.pt")} != expected_names():
        raise ValueError("missing or unexpected tensor artifact")
    return m


def run(root, output):
    manifests = {(lane, rank): manifest(root, lane, rank)
                 for lane in ("baseline_a", "baseline_b", "margin8") for rank in range(2)}
    for rank in range(2):
        a = manifests["baseline_a", rank]
        for lane in ("baseline_b", "margin8"):
            b = manifests[lane, rank]
            for key in ("te_path", "cases", "sm_count"):
                if a[key] != b[key]:
                    raise ValueError(f"lane metadata differs: {key}")

    comparisons = []
    status = "PASS"
    for lane in ("baseline_b", "margin8"):
        different = []
        for rank in range(2):
            reference = root / "baseline_a" / f"rank-{rank:02d}"
            candidate = root / lane / f"rank-{rank:02d}"
            for name in sorted(expected_names()):
                result = compare_file(reference / name, candidate / name, expected_tensor(name))
                if result["different_elements"]:
                    different.append({"rank": rank, "name": name, **result})
        comparisons.append({"candidate": lane, "different": different})
        if different:
            status = "BASELINE_NONDETERMINISTIC" if lane == "baseline_b" else "MARGIN_MISMATCH"
            break
    result = {"status": status, "comparison": "exact", "comparisons": comparisons,
              "scope": "2-rank TE BF16 full projection tensors, GA4, 3 GPU AdamW updates; no images or full model"}
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"status": status, "compared_lanes": [x["candidate"] for x in comparisons]}), flush=True)
    return status == "PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    return 0 if run(args.root, args.out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
