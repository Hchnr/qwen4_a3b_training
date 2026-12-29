#!/usr/bin/env python3
"""Offline expert-placement simulation from real aggregated router records.

The result is a hypothesis, not an applied expert permutation, a performance
measurement, or an equivalence test. Counts include padding and combine the GA
microbatches. Mapping model/optimizer state, checkpointing and distributed
routing is deliberately outside the scope of this standalone analyzer.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def balance_experts(weights: list[int], ep: int) -> list[list[int]]:
    if type(ep) is not int or ep < 1 or not weights or len(weights) % ep:
        raise ValueError('expert count must be positive and divisible by EP')
    if any(type(n) is not int or n < 0 for n in weights):
        raise ValueError('expert counts must be nonnegative integers')
    limit = len(weights) // ep
    groups = [[] for _ in range(ep)]
    totals = [0] * ep
    for expert in sorted(range(len(weights)), key=lambda i: (-weights[i], i)):
        destination = min((i for i in range(ep) if len(groups[i]) < limit),
                          key=lambda i: (totals[i], i))
        groups[destination].append(expert)
        totals[destination] += weights[expert]
    return groups


def max_over_mean(weights: list[int], groups: list[list[int]]) -> float:
    if not groups or sorted(i for group in groups for i in group) != list(range(len(weights))):
        raise ValueError('mapping must contain every expert exactly once')
    if any(len(group) != len(weights) // len(groups) for group in groups):
        raise ValueError('groups must be equal-sized')
    total = sum(weights)
    if total <= 0:
        raise ValueError('no routed assignments')
    return max(sum(weights[i] for i in group) for group in groups) * len(groups) / total


def summarize(values: list[float]) -> dict:
    if not values:
        raise ValueError('no held-out observations')
    ordered = sorted(values)
    return {'p50': statistics.median(ordered), 'p95': ordered[int(.95 * (len(ordered) - 1))],
            'max': ordered[-1]}


def analyze(roots: list[Path], train_steps: set[int], heldout_steps: set[int],
            *, ep: int, num_experts: int) -> dict:
    if not train_steps or not heldout_steps or train_steps & heldout_steps:
        raise ValueError('training and held-out steps must be nonempty and disjoint')
    if ep < 1 or num_experts < 1 or num_experts % ep:
        raise ValueError('invalid EP or expert count')
    wanted = train_steps | heldout_steps
    counts = defaultdict(lambda: [0] * num_experts)
    layer_sets = {}
    hashes = {}
    for node, root in enumerate(roots):
        for rank in range(node * ep, (node + 1) * ep):
            path = root / 'router_metrics' / f'dp_rank_{rank:05d}.jsonl'
            data = path.read_bytes()
            hashes[str(path)] = hashlib.sha256(data).hexdigest()
            seen = set()
            for line in data.splitlines():
                row = json.loads(line)
                step = row['iteration']
                if step not in wanted:
                    continue
                if row['rank'] != rank or step in seen:
                    raise ValueError('duplicate step or incorrect rank')
                seen.add(step)
                names = [layer['layer'] for layer in row['layers']]
                if len(names) != len(set(names)) or not names:
                    raise ValueError('duplicate or missing layers')
                for layer in row['layers']:
                    weights = layer['expert_counts']
                    if (len(weights) != num_experts or any(type(n) is not int or n < 0 for n in weights)
                            or type(layer['tokens']) is not int or layer['tokens'] <= 0
                            or type(layer['topk']) is not int or not 1 <= layer['topk'] <= num_experts
                            or layer['expected_assignments'] != layer['tokens'] * layer['topk']
                            or sum(weights) != layer['actual_assignments']
                            or layer['actual_assignments'] != layer['expected_assignments']
                            or layer['omitted_assignments'] != 0):
                        raise ValueError('invalid or dropped routing assignments')
                    acc = counts[node, step, layer['layer']]
                    for i, value in enumerate(weights):
                        acc[i] += value
                if step not in layer_sets:
                    layer_sets[step] = set(names)
                if set(names) != layer_sets[step]:
                    raise ValueError('inconsistent layers between ranks')
            if seen != wanted:
                raise ValueError(f'missing steps in {path}')
    if not roots or len(set(map(frozenset, layer_sets.values()))) != 1:
        raise ValueError('missing roots or inconsistent layers between steps')
    layers = sorted(next(iter(layer_sets.values())))
    mapping = {}
    for layer in layers:
        weights = [sum(counts[node, step, layer][expert] for node in range(len(roots))
                       for step in train_steps) for expert in range(num_experts)]
        mapping[layer] = balance_experts(weights, ep)
    default = [list(range(i * (num_experts // ep), (i + 1) * (num_experts // ep))) for i in range(ep)]
    results = []
    for node in range(len(roots)):
        before, after = [], []
        per_step = []
        for step in sorted(heldout_steps):
            step_before, step_after = [], []
            for layer in layers:
                weights = counts[node, step, layer]
                step_before.append(max_over_mean(weights, default))
                step_after.append(max_over_mean(weights, mapping[layer]))
            before.extend(step_before)
            after.extend(step_after)
            per_step.append({'step': step, 'baseline_max_mean': summarize(step_before),
                             'permuted_max_mean': summarize(step_after),
                             'improved_layers': sum(new < old for old, new in
                                                    zip(step_before, step_after, strict=True))})
        results.append({'node': node, 'layer_steps': len(before), 'baseline_max_mean': summarize(before),
                        'permuted_max_mean': summarize(after),
                        'per_step': per_step,
                        'improved_layer_steps': sum(new < old for old, new in zip(before, after, strict=True))})
    return {'train_steps': sorted(train_steps), 'heldout_steps': sorted(heldout_steps),
            'world_size': len(roots) * ep, 'ep': ep, 'num_experts': num_experts,
            'inputs_sha256': hashes, 'results': results, 'expert_mapping_hypothesis': mapping,
            'limitations': ('Simulation only; counts include padding and aggregate GA microbatches. '
                            'No runtime mapping, elapsed time, compute, memory, checkpoint or convergence measured.')}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node-training', action='append', type=Path, required=True,
                   help='each ordered node-local training directory, one EP group per node')
    p.add_argument('--train-steps', type=int, nargs='+', required=True)
    p.add_argument('--heldout-steps', type=int, nargs='+', required=True)
    p.add_argument('--ep', type=int, default=8)
    p.add_argument('--num-experts', type=int, default=512)
    a = p.parse_args()
    print(json.dumps(analyze(a.node_training, set(a.train_steps), set(a.heldout_steps),
                             ep=a.ep, num_experts=a.num_experts), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
