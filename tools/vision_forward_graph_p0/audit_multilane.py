"""Check diagnostic record coverage/invariants; never infer numerical PASS."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


LANES = ("baseline_a", "baseline_b", "candidate_a", "candidate_b")
PAIRS = (("baseline_b", "baseline_a"), ("candidate_a", "baseline_a"),
         ("candidate_b", "baseline_a"), ("candidate_b", "candidate_a"))
SCHEDULE = (LANES, tuple(reversed(LANES)), (LANES[2], LANES[3], LANES[0], LANES[1]),
            (LANES[1], LANES[0], LANES[3], LANES[2]))


def _unique(rows, fields, expected, event):
    found = Counter(tuple(row[field] for field in fields) for row in rows)
    if len(rows) != len(expected) or set(found) != set(expected) or any(n != 1 for n in found.values()):
        raise ValueError(f"incomplete or duplicate {event} records")


def audit_rank(rows, rank, seed):
    if not rows or any(row.get("rank") != rank for row in rows):
        raise ValueError("rank mismatch or empty output")
    if rows[-1].get("event") != "complete_metrics_only" or rows[-1].get("updates_completed") != 3:
        raise ValueError("missing metric completion")
    conf = [row for row in rows if row.get("event") == "configuration"]
    if (len(conf) != 1 or conf[0].get("seed") != seed or tuple(conf[0].get("lanes", ())) != LANES
            or conf[0].get("numerical_pass") is not None or conf[0].get("graph_scope") != "one_three_layer_no_grad_forward"):
        raise ValueError("unexpected diagnostic configuration")
    grid = {(step, slot) for step in range(3) for slot in range(4)}
    orders = [r for r in rows if r.get("event") == "lane_order"]
    _unique(orders, ("step", "slot"), grid, "lane_order")
    if any(tuple(r["lanes"]) != SCHEDULE[(r["step"] + r["slot"]) % 4] for r in orders):
        raise ValueError("invalid lane schedule")
    micros = [r for r in rows if r.get("event") == "microbatch"]
    _unique(micros, ("step", "slot", "lane"), {(s, m, lane) for s, m in grid for lane in LANES}, "microbatch")
    for r in micros:
        candidate = r["lane"] in LANES[2:]
        if (r["intended_logical_group_replays"] != int(candidate)
                or r["actual_group_replays"] != (5 if candidate else 0)):
            raise ValueError("unexpected candidate replay count")
    frames = [r for r in rows if r.get("event") == "frame_perturbation"]
    _unique(frames, ("step", "slot", "lane", "layer", "frame"),
            {(s, m, lane, layer, frame) for s, m in grid for lane in LANES
             for layer in range(3) for frame in range(3)}, "frame_perturbation")
    if any(not (r["other_frames_bitwise_equal"] and r["perturbed_frame_changed"] and r["same_rng_transition"])
           for r in frames):
        raise ValueError("frame isolation or RNG transition failed")
    outer = [r for r in rows if r.get("event") == "checkpoint_outer_rng"]
    _unique(outer, ("step", "slot", "lane"), {(s, m, lane) for s, m in grid for lane in LANES}, "checkpoint_outer_rng")
    if not all(r["restored"] for r in outer):
        raise ValueError("checkpoint outer RNG was not restored")
    layer = [r for r in rows if r.get("event") == "checkpoint_layer_rng"]
    _unique(layer, ("step", "slot", "lane", "layer"),
            {(s, m, lane, i) for s, m in grid for lane in LANES for i in range(3)}, "checkpoint_layer_rng")
    if not all(r["matches_forward"] for r in layer):
        raise ValueError("checkpoint layer RNG differs from recorded forward")
    rng = [r for r in rows if r.get("event") == "rng_comparison"]
    _unique(rng, ("step", "slot", "lane", "reference", "layer", "phase"),
            {(s, m, trial, reference, i, phase) for s, m in grid for trial, reference in PAIRS
             for i in range(3) for phase in ("logical_forward", "checkpoint_recompute")}, "rng_comparison")
    if not all(r["matches_baseline"] for r in rng):
        raise ValueError("RNG trajectory differs between diagnostic lanes")
    stale = [r for r in rows if r.get("event") == "stale_graph_rejected"]
    _unique(stale, ("step",), {(s,) for s in range(3)}, "stale_graph_rejected")
    if any(r["graph_handles"] != 8 or not r["before_and_after_update"] or r["cuda_replay_launched"] for r in stale):
        raise ValueError("stale graph rejection incomplete")
    metrics = [r for r in rows if r.get("event") == "tensor_metrics"]
    if len(metrics) != 3792:
        raise ValueError("unexpected tensor comparison count")
    keys = defaultdict(set)
    for row in metrics:
        pair = (row["trial"], row["reference"])
        key = (row["category"], row["step"], row["slot"], row["name"])
        if pair not in PAIRS or key in keys[pair]:
            raise ValueError("unknown pair or duplicate tensor comparison")
        keys[pair].add(key)
        value = row["metrics"]
        if any(value[side][kind] for side in ("reference_nonfinite", "actual_nonfinite")
               for kind in ("nan", "posinf", "neginf")):
            raise ValueError("nonfinite diagnostic tensor")
        if (row["category"] == "initial_weight" or
                (row["category"] == "activations" and row["name"] in ("input", "upstream"))):
            if value["max_abs"] != 0:
                raise ValueError("initial weights, inputs or upstream gradients differ")
    if set(keys) != set(PAIRS) or any(len(keys[pair]) != 948 or keys[pair] != keys[PAIRS[0]] for pair in PAIRS):
        raise ValueError("comparison pairs do not cover the same tensor positions")
    common = keys[PAIRS[0]]
    names = {name for category, step, slot, name in common
             if category == "initial_weight" and step == -1 and slot is None}
    if len(names) != 36:
        raise ValueError("expected 36 initial vision parameters")
    expected = ({("initial_weight", -1, None, name) for name in names}
                | {("activations", s, m, name) for s, m in grid
                   for name in ("input", "output", "input_grad", "upstream")}
                | {("parameter_gradient", s, m, name) for s, m in grid for name in names}
                | {("adam_state", s, None, f"{kind}/{name}") for s in range(3) for name in names
                   for kind in ("master_fp32", "exp_avg_fp32", "exp_avg_sq_fp32", "weight_bf16")})
    if common != expected:
        raise ValueError("tensor comparison categories, steps or parameter coverage are incomplete")
    memory = [r for r in rows if r.get("event") == "memory"]
    if (len(memory) != 1 or memory[0]["peak_allocated_bytes"] <= 0
            or memory[0]["peak_reserved_bytes"] < memory[0]["peak_allocated_bytes"]
            or memory[0]["num_alloc_retries"] < 0 or memory[0]["num_ooms"] < 0):
        raise ValueError("invalid or missing memory telemetry")
    return memory[0]


def audit(folder, seed):
    result = []
    for rank in range(2):
        with (folder / f"rank_{rank:03d}.jsonl").open() as stream:
            result.append(audit_rank([json.loads(line) for line in stream], rank, seed))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    for item in audit(args.folder, args.seed):
        print(json.dumps(item, allow_nan=False))
    print("specified invariants recorded; numerical and full-model equivalence NOT established")
