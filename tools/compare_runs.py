"""Compare strict restart traces by ordinary DP rank and global slot."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


_TRACE_NAME = re.compile(r"dp_rank_(\d{5,})\.jsonl\Z")
_EXACT_FIELDS = (
    "iteration", "source", "key", "epoch", "position", "worker", "index", "chunk", "input_ids_hash", "labels_hash",
    "mask_hash", "grid", "pixels_hash", "lr", "optimizer_step", "supervised_tokens", "skips",
)


def _read_trace(run: Path, first: int, last: int, expected_dp_size: int | None, expected_ga: int | None):
    traces = {}
    batches = defaultdict(dict)
    ranks = set()
    for path in sorted((run / "trace").glob("dp_rank_*.jsonl")):
        match = _TRACE_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"invalid trace filename {path}")
        rank = int(match[1])
        if rank in ranks:
            raise ValueError(f"duplicate DP rank {rank} in {run}")
        ranks.add(rank)
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"expected an object in {path} line {line_number}")
                iteration = record.get("iteration")
                if type(iteration) is not int:
                    raise ValueError(f"missing iteration in {path} line {line_number}")
                if not first <= iteration <= last:
                    continue
                global_id = record.get("global_id")
                if type(global_id) is not int or global_id < 0 or record.get("rank") != rank:
                    raise ValueError(f"invalid microbatch identity in {path} line {line_number}")
                for name in (*_EXACT_FIELDS, "loss"):
                    if name not in record or record[name] is None:
                        raise ValueError(f"missing {name} in {path} line {line_number}")
                for name in ("loss", "lr"):
                    if type(record[name]) not in (float, int) or not math.isfinite(record[name]):
                        raise ValueError(f"non-finite {name} in {path} line {line_number}")
                if (rank, global_id) in traces:
                    raise ValueError(f"duplicate (rank={rank}, global_id={global_id}) in {run}")
                traces[rank, global_id] = record
                batches[iteration].setdefault(rank, []).append(global_id)
    count = expected_dp_size if expected_dp_size is not None else len(ranks)
    if count < 1 or ranks != set(range(count)):
        raise ValueError(f"missing DP rank traces in {run}: found {sorted(ranks)}, expected 0 through {count - 1}")

    grad_accumulation = expected_ga
    for iteration in range(first, last + 1):
        by_rank = batches[iteration]
        if set(by_rank) != ranks:
            raise ValueError(f"iteration {iteration} in {run} is missing DP rank records")
        if grad_accumulation is None:
            grad_accumulation = len(by_rank[0])
        start = (iteration - 1) * grad_accumulation
        expected_slots = list(range(start, start + grad_accumulation))
        if any(slots != expected_slots for slots in by_rank.values()):
            raise ValueError(f"iteration {iteration} in {run} has missing, extra, or out-of-order microbatches")
    return traces


def _read_run_snapshot(run: Path) -> dict | None:
    path = run / "run_config.json"
    if not path.exists():
        return None
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict):
        raise ValueError(f"invalid run snapshot {path}")
    return snapshot


def _snapshot_topology(snapshot: dict) -> tuple[int, int]:
    settings = snapshot.get("settings")
    parallel = settings.get("parallel") if isinstance(settings, dict) else None
    axes = [parallel.get(name) for name in ("tp", "pp", "cp")] if isinstance(parallel, dict) else []
    world, ga = snapshot.get("world_size"), snapshot.get("gradient_accumulation")
    if len(axes) != 3 or any(type(value) is not int or value < 1 for value in (world, ga, *axes)):
        raise ValueError("run snapshot is missing ordinary DP topology or gradient accumulation")
    dp_size, remainder = divmod(world, math.prod(axes))
    if remainder or dp_size < 1:
        raise ValueError("invalid model parallel dimensions in run snapshot")
    return dp_size, ga


def compare_runs(
    baseline: Path,
    resumed: Path,
    first: int,
    last: int,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    expected_dp_size: int | None = None,
) -> dict:
    if first < 1 or last < first:
        raise ValueError("require 1 <= from-step <= to-step")
    if not all(math.isfinite(value) and value >= 0 for value in (atol, rtol)):
        raise ValueError("loss tolerances must be finite and nonnegative")
    left_snapshot = _read_run_snapshot(baseline)
    right_snapshot = _read_run_snapshot(resumed)
    if left_snapshot is not None and right_snapshot is not None and left_snapshot != right_snapshot:
        raise ValueError("run snapshots differ; exact restart comparison requires the same settings, topology and code")
    snapshot = left_snapshot if left_snapshot is not None else right_snapshot
    expected_ga = None
    if snapshot is not None:
        snapshot_dp_size, expected_ga = _snapshot_topology(snapshot)
        if expected_dp_size is not None and expected_dp_size != snapshot_dp_size:
            raise ValueError("expected DP size disagrees with the saved run snapshot")
        expected_dp_size = snapshot_dp_size
    results = {"from_step": first, "to_step": last, "atol": atol, "rtol": rtol, "differences": []}
    expected = _read_trace(baseline, first, last, expected_dp_size, expected_ga)
    actual = _read_trace(resumed, first, last, expected_dp_size, expected_ga)
    differences = results["differences"]
    max_loss_abs_error = 0.0
    for rank, global_id in sorted(expected.keys() | actual.keys()):
        left = expected.get((rank, global_id))
        right = actual.get((rank, global_id))
        identity = {"rank": rank, "global_id": global_id}
        if left is None or right is None:
            differences.append({**identity, "field": "missing_microbatch", "baseline": bool(left), "resumed": bool(right)})
            continue
        for field in _EXACT_FIELDS:
            if left[field] != right[field]:
                differences.append({**identity, "field": field, "baseline": left[field], "resumed": right[field]})
        loss_abs_error = abs(left["loss"] - right["loss"])
        max_loss_abs_error = max(max_loss_abs_error, loss_abs_error)
        if loss_abs_error > atol + rtol * abs(left["loss"]):
            differences.append({**identity, "field": "loss", "baseline": left["loss"], "resumed": right["loss"]})
    results.update({
        "status": "FAIL" if differences else "PASS",
        "compared_records": len(expected.keys() & actual.keys()),
        "max_loss_abs_error": max_loss_abs_error,
    })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--resumed", type=Path, required=True)
    parser.add_argument("--from-step", type=int, required=True)
    parser.add_argument("--to-step", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--expected-dp-size", type=int)
    args = parser.parse_args()
    try:
        report = compare_runs(
            args.baseline, args.resumed, args.from_step, args.to_step,
            atol=args.atol, rtol=args.rtol, expected_dp_size=args.expected_dp_size,
        )
    except (OSError, ValueError) as exc:
        report = {"status": "FAIL", "error": str(exc)}
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "resume_check.json"
    result_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['status']} {result_path}")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
