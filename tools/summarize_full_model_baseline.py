"""Describe per-tensor errors from a completed, zero-tolerance baseline comparison.

This is not an equivalence decision, a tolerance selector, or an element-error
histogram. It reads the comparator JSON only, never the raw snapshot binaries.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def _percentiles(values):
    values = sorted(values)
    if not values:
        return None
    def quantile(q):
        point = q * (len(values) - 1)
        lower = int(point)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (point - lower)
    return {"min": values[0], "p50": quantile(.5), "p90": quantile(.9),
            "p99": quantile(.99), "max": values[-1]}


def _category(entry):
    stage, name = entry["stage"], entry["name"]
    if stage.endswith("optimizer"):
        return name.rsplit("::", 1)[-1]
    if stage == "initial-weights":
        return "initial_weights"
    return stage.rsplit("-", 1)[-1]


def summarize(result):
    if result.get("atol") != 0 or result.get("rtol") != 0:
        raise ValueError("Baseline tensor comparison must have zero tolerances")
    if result.get("run_configs", {}).get("comparison") != "repeat" or result["run_configs"].get("status") != "PASS":
        raise ValueError("Baseline comparison requires matched repeat provenance")
    trace = result.get("traces", {})
    if trace.get("atol") != 0 or trace.get("rtol") != 0:
        raise ValueError("Baseline trace comparison must have zero tolerances")
    tensors = result.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("No global tensors in comparator result")
    groups, seen = {}, set()
    for row in tensors:
        key = (row["stage"], row["name"])
        if key in seen:
            raise ValueError(f"Duplicate global tensor: {key}")
        seen.add(key)
        count, different, nonfinite = row["compared_elements"], row["violations"], row["nonfinite"]
        maximum, relative = row["max_absolute_difference"], row["relative_l2"]
        if (not isinstance(count, int) or count < 0 or not isinstance(different, int) or different < 0
                or not isinstance(nonfinite, int) or nonfinite < 0 or different + nonfinite > count
                or not math.isfinite(maximum) or maximum < 0
                or (relative is not None and (not math.isfinite(relative) or relative < 0))):
            raise ValueError(f"Invalid tensor statistics: {key}")
        group_key = f'{row["stage"]}/{_category(row)}'
        groups.setdefault(group_key, []).append(row)
    summary = {}
    for name, rows in sorted(groups.items()):
        count = sum(x["compared_elements"] for x in rows)
        different = sum(x["violations"] for x in rows)
        summary[name] = dict(tensors=len(rows), elements=count, nonzero_element_differences=different,
            fraction_nonzero=different / count if count else None,
            nonfinite=sum(x["nonfinite"] for x in rows),
            tensor_max_abs_percentiles=_percentiles([x["max_absolute_difference"] for x in rows]),
            tensor_relative_l2_percentiles=_percentiles([x["relative_l2"] for x in rows if x["relative_l2"] is not None]),
            tensor_relative_l2_undefined=sum(x["relative_l2"] is None for x in rows))
    traces = {}
    for row in trace.get("values", []):
        delta = row["absolute_difference"]
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("Invalid trace difference")
        traces.setdefault(row["field"], []).append(delta)
    return dict(kind="descriptive_baseline_only", equivalence_decision=None,
                original_zero_tolerance_status=result.get("status"),
                note="Percentiles are across per-tensor summary statistics, not per-element differences. "
                     "Nonzero counts use exact numerical equality. No tolerance has been chosen.",
                steps=result.get("steps"), world_size=result.get("world_size"),
                tensor_groups=summary,
                trace_absolute_difference_percentiles={k: _percentiles(v) for k, v in sorted(traces.items())},
                per_tensor=tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = args.input.read_bytes()
    result = summarize(json.loads(data))
    result["input_sha256"] = hashlib.sha256(data).hexdigest()
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Descriptive baseline statistics written; no equivalence decision made.")


if __name__ == "__main__":
    main()
