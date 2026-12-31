#!/usr/bin/env python3
"""Offline EP load estimates from rank-level aggregate router metrics.

The input counts aggregate all microbatches in each optimizer step and include
physical padding. The output is not a measurement of latency or throughput.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_counts(directories, first, last, *, ep_size=8, experts=512, layers=49,
                microbatches=2, tokens=6144, topk=10):
    if len(directories) != 2 or first < 1 or last < first:
        raise ValueError("expected two nodes and an ordered positive window")
    counts = np.zeros((last - first + 1, 2, layers, experts), dtype=np.int64)
    names = None
    hashes = []
    for node, directory in enumerate(directories):
        paths = sorted(Path(directory).glob("dp_rank_*.jsonl"))
        if len(paths) != ep_size:
            raise ValueError("incorrect rank file count")
        for local_rank, path in enumerate(paths):
            rank = node * ep_size + local_rank
            if path.name != f"dp_rank_{rank:05d}.jsonl":
                raise ValueError("incorrect rank filename")
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            found = set()
            with path.open() as stream:
                for raw in stream:
                    row = json.loads(raw)
                    step = row["iteration"]
                    if step < first or step > last:
                        continue
                    if row["rank"] != rank or step in found:
                        raise ValueError("rank or step mismatch")
                    found.add(step)
                    entries = row["layers"]
                    row_names = [entry["layer"] for entry in entries]
                    if names is None:
                        names = row_names
                    if len(entries) != layers or row_names != names or len(set(names)) != layers:
                        raise ValueError("inconsistent layer identity")
                    if row["microbatches"] != microbatches:
                        raise ValueError("incorrect gradient accumulation")
                    for layer, entry in enumerate(entries):
                        values = np.asarray(entry["expert_counts"], dtype=np.int64)
                        if (values.shape != (experts,) or np.any(values < 0)
                                or entry["tokens"] != tokens or entry["topk"] != topk
                                or entry["expected_assignments"] != tokens * topk
                                or entry["actual_assignments"] != tokens * topk
                                or int(values.sum()) != tokens * topk
                                or entry["omitted_assignments"] != 0
                                or entry["invalid_token_rows"] != 0):
                            raise ValueError("invalid router assignment count")
                        counts[step - first, node, layer] += values
            if found != set(range(first, last + 1)):
                raise ValueError("missing router steps")
    return counts, names, hashes


def validate_placement(p, layers, experts, ep_size):
    if p.shape != (layers, ep_size, experts // ep_size):
        raise ValueError("invalid placement shape")
    for layer in p:
        if sorted(layer.flatten().tolist()) != list(range(experts)):
            raise ValueError("placement is not a permutation")


def fit_placement(counts, ep_size):
    weights = counts.sum(axis=(0, 1))
    layers, experts = weights.shape
    if experts % ep_size:
        raise ValueError("experts must divide EP")
    placement = np.empty((layers, ep_size, experts // ep_size), dtype=np.int64)
    for layer in range(layers):
        bins = [[] for _ in range(ep_size)]
        loads = [0] * ep_size
        for expert in np.argsort(-weights[layer], kind="stable"):
            eligible = [i for i in range(ep_size) if len(bins[i]) < experts // ep_size]
            owner = min(eligible, key=lambda i: (loads[i], len(bins[i]), i))
            bins[owner].append(int(expert))
            loads[owner] += int(weights[layer, expert])
        placement[layer] = bins
    validate_placement(placement, layers, experts, ep_size)
    return placement


def score(counts, placement):
    steps, nodes, layers, experts = counts.shape
    ep_size = placement.shape[1]
    validate_placement(placement, layers, experts, ep_size)
    grouped = np.stack([np.stack([counts[:, :, layer, owner].sum(axis=-1)
                                   for owner in placement[layer]], axis=-1)
                        for layer in range(layers)], axis=2)
    mean = grouped.mean(axis=-1)
    if np.any(mean <= 0):
        raise ValueError("empty layer")
    ratio = grouped.max(axis=-1) / mean
    return {"count": int(steps * nodes * layers), "p50": float(np.percentile(ratio, 50)),
            "p95": float(np.percentile(ratio, 95)), "max": float(ratio.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node0", type=Path)
    parser.add_argument("node1", type=Path)
    parser.add_argument("--historical-placement", type=Path)
    parser.add_argument("--placement-out", type=Path)
    args = parser.parse_args()
    counts, layers, hashes = read_counts([args.node0, args.node1], 10, 59)
    fitted = fit_placement(counts[:25], 8)
    contiguous = np.broadcast_to(np.arange(512).reshape(1, 8, 64), (49, 8, 64))
    options = {"contiguous": contiguous, "greedy_3k": fitted}
    if args.historical_placement:
        old = json.loads(args.historical_placement.read_text())
        if old["layers"] != layers or old["ep_size"] != 8 or old["experts"] != 512:
            raise ValueError("historical placement metadata mismatch")
        options["greedy_2k"] = np.asarray(old["logical_experts_by_layer_and_owner"], dtype=np.int64)
    result = {window: {name: score(values, placement) for name, placement in options.items()}
              for window, values in (("fit_10_34", counts[:25]), ("holdout_35_59", counts[25:]))}
    if args.placement_out:
        document = {"format": "offline_expert_placement_v1", "ep_size": 8, "experts": 512,
                    "layers": layers, "fit_steps": [10, 34], "holdout_steps": [35, 59],
                    "logical_experts_by_layer_and_owner": fitted.tolist(), "input_sha256": hashes,
                    "note": "Offline diagnostic only; no verified training or checkpoint mapping."}
        with args.placement_out.open("x") as stream:
            json.dump(document, stream, sort_keys=True)
            stream.write("\n")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
