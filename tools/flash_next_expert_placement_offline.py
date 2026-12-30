#!/usr/bin/env python3
"""Evaluate fixed per-layer EP placement on recorded aggregate router counts.

This offline diagnostic does not change expert identities or training. Each
input JSONL is one rank's router_metrics output. Counts cover an optimizer
update, so this cannot reconstruct per-microbatch load or runtime speedup.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_counts(node_dirs, *, steps, experts, layers, ranks_per_node, microbatches,
                expected_tokens=None, expected_topk=None):
    counts = np.zeros((steps, len(node_dirs), layers, experts), dtype=np.int64)
    layer_names = None
    for node, directory in enumerate(node_dirs):
        paths = sorted(Path(directory).glob("dp_rank_*.jsonl"))
        if len(paths) != ranks_per_node:
            raise ValueError(f"node {node} has {len(paths)} rank files, expected {ranks_per_node}")
        actual_ranks = set()
        for path in paths:
            seen_steps = set()
            file_rank = None
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    rank, step = row["rank"], row["iteration"]
                    if file_rank is None:
                        if rank in actual_ranks or path.name != f"dp_rank_{rank:05d}.jsonl":
                            raise ValueError(f"duplicate rank in {path}")
                        file_rank = rank
                        actual_ranks.add(rank)
                    elif rank != file_rank:
                        raise ValueError(f"rank changed within {path}")
                    if step in seen_steps or not 1 <= step <= steps:
                        raise ValueError(f"duplicate or invalid step in {path}")
                    seen_steps.add(step)
                    entries = row["layers"]
                    names = [entry["layer"] for entry in entries]
                    if layer_names is None:
                        layer_names = names
                    if names != layer_names or len(names) != layers or row["microbatches"] != microbatches:
                        raise ValueError(f"inconsistent layers or microbatches in {path}")
                    for layer, entry in enumerate(entries):
                        values = np.asarray(entry["expert_counts"], dtype=np.int64)
                        if (values.shape != (experts,) or np.any(values < 0)
                                or values.sum() != entry["actual_assignments"]
                                or entry["actual_assignments"] != entry["expected_assignments"]
                                or entry["omitted_assignments"] != 0
                                or (expected_tokens is not None and entry.get("tokens") != expected_tokens)
                                or (expected_topk is not None and entry.get("topk") != expected_topk)
                                or (expected_tokens is not None and expected_topk is not None
                                    and entry["actual_assignments"] != expected_tokens * expected_topk)
                                or entry.get("invalid_token_rows", 0) != 0):
                            raise ValueError(f"invalid router counts in {path}, step {step}")
                        counts[step - 1, node, layer] += values
            if seen_steps != set(range(1, steps + 1)):
                raise ValueError(f"missing steps in {path}")
        expected_ranks = set(range(node * ranks_per_node, (node + 1) * ranks_per_node))
        if actual_ranks != expected_ranks:
            raise ValueError(f"unexpected rank identities on node {node}")
    return counts, layer_names


def greedy_placement(fit_counts, groups):
    """Balance fixed-capacity groups using only the supplied fit window."""
    weights = fit_counts.sum(axis=(0, 1))
    layers, experts = weights.shape
    if experts % groups:
        raise ValueError("experts must divide evenly across groups")
    capacity = experts // groups
    result = np.empty((layers, groups, capacity), dtype=np.int64)
    for layer in range(layers):
        bins = [[] for _ in range(groups)]
        loads = [0] * groups
        for expert in np.argsort(-weights[layer], kind="stable"):
            choices = [g for g in range(groups) if len(bins[g]) < capacity]
            group = min(choices, key=lambda g: (loads[g], len(bins[g]), g))
            bins[group].append(int(expert))
            loads[group] += int(weights[layer, expert])
        result[layer] = bins
    validate_placement(result, experts)
    return result


def validate_placement(placement, experts):
    for layer in placement:
        if sorted(layer.reshape(-1).tolist()) != list(range(experts)):
            raise ValueError("each layer must contain every expert exactly once")


def score(counts, placement):
    validate_placement(placement, counts.shape[-1])
    grouped = np.stack([
        np.stack([counts[:, :, layer, experts].sum(axis=-1) for experts in placement[layer]], axis=-1)
        for layer in range(counts.shape[2])
    ], axis=2)
    mean = grouped.mean(axis=-1)
    if np.any(mean == 0):
        raise ValueError("zero-assignment layer")
    ratios = grouped.max(axis=-1) / mean
    return {"count": int(ratios.size), "mean": float(ratios.mean()),
            "p50": float(np.percentile(ratios, 50)),
            "p95": float(np.percentile(ratios, 95)), "max": float(ratios.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node_dirs", nargs=2, type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--fit-first", type=int, default=10)
    parser.add_argument("--fit-last", type=int, default=34)
    parser.add_argument("--holdout-first", type=int, default=35)
    parser.add_argument("--holdout-last", type=int, default=59)
    parser.add_argument("--seed", type=int, default=1230)
    parser.add_argument("--placement-out", type=Path,
                        help="optionally write a new offline-only placement file; never overwrite")
    args = parser.parse_args()
    if not (1 <= args.fit_first <= args.fit_last < args.holdout_first <= args.holdout_last <= args.steps):
        parser.error("fit and holdout must be nonempty, ordered, disjoint, and within the trace")
    x, layers = load_counts(args.node_dirs, steps=args.steps, experts=512, layers=49,
                            ranks_per_node=8, microbatches=4, expected_tokens=8192, expected_topk=10)
    fit = x[args.fit_first - 1:args.fit_last]
    holdout = x[args.holdout_first - 1:args.holdout_last]
    contiguous = np.broadcast_to(np.arange(512).reshape(1, 8, 64), (49, 8, 64))
    random = np.stack([np.random.default_rng(args.seed + layer).permutation(512).reshape(8, 64)
                       for layer in range(49)])
    greedy = greedy_placement(fit, 8)
    if args.placement_out is not None:
        inputs = []
        for node, directory in enumerate(args.node_dirs):
            for path in sorted(directory.glob("dp_rank_*.jsonl")):
                inputs.append({"node": node, "file": path.name,
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        placement_record = {"format": "offline_expert_placement_v1", "ep_size": 8,
                            "experts": 512, "fit_steps": [args.fit_first, args.fit_last],
                            "holdout_steps": [args.holdout_first, args.holdout_last],
                            "layers": layers, "logical_experts_by_layer_and_owner": greedy.tolist(),
                            "input_files": inputs,
                            "note": "Offline diagnostic only; not a verified training/checkpoint mapping."}
        with args.placement_out.open("x") as output:
            json.dump(placement_record, output, sort_keys=True)
            output.write("\n")
    print(json.dumps({
        "fit_steps": [args.fit_first, args.fit_last],
        "holdout_steps": [args.holdout_first, args.holdout_last],
        "seed": args.seed,
        "layers": layers,
        "scores": {window: {name: score(values, placement) for name, placement in
                             [("contiguous", contiguous), ("random", random), ("greedy_fit", greedy)]}
                   for window, values in [("fit", fit), ("holdout", holdout)]},
        "limitation": "Four-microbatch aggregate router assignments; not per-microbatch load or throughput."
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
