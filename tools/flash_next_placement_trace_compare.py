#!/usr/bin/env python3
"""Offline simulation of static expert placement on recorded physical routes.

Not a throughput benchmark: this aggregates GA microbatches and includes padding.
It estimates only the largest rank's count divided by EP's mean, not latency.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import statistics


def read_counts(root, steps):
    counts = collections.defaultdict(lambda: [0] * 512)
    seen, input_hashes = set(), {}
    layers = {f'trunk.{i}' for i in range(48)} | {'mtp.0'}
    for rank in range(16):
        node = rank // 8
        path = root / f'node{node}/training/router_metrics/dp_rank_{rank:05}.jsonl'
        input_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                step = row['iteration']
                if step not in steps:
                    continue
                if row['rank'] != rank or (rank, step) in seen:
                    raise ValueError(f'duplicate or wrong rank {rank} step {step}')
                seen.add((rank, step))
                if len(row['layers']) != 49 or {x['layer'] for x in row['layers']} != layers:
                    raise ValueError('incomplete layer inventory')
                for layer in row['layers']:
                    v = layer['expert_counts']
                    if (len(v) != 512 or any(type(x) is not int or x < 0 for x in v)
                            or layer['topk'] != 10 or layer['omitted_assignments'] != 0
                            or sum(v) != layer['tokens'] * 10
                            or layer['actual_assignments'] != sum(v)):
                        raise ValueError('invalid recorded aggregate top-10 assignments')
                    target = counts[node, step, layer['layer']]
                    for i, x in enumerate(v):
                        target[i] += x
    if seen != {(rank, step) for rank in range(16) for step in steps}:
        raise ValueError('incomplete rank/step coverage')
    return counts, sorted(layers), input_hashes


def fit(counts, layers, steps):
    mapping = {}
    for layer in layers:
        train = [sum(counts[node, step, layer][i] for node in range(2) for step in steps)
                 for i in range(512)]
        groups, loads = [[] for _ in range(8)], [0] * 8
        for expert in sorted(range(512), key=lambda i: (-train[i], i)):
            rank = min((j for j in range(8) if len(groups[j]) < 64), key=lambda j: (loads[j], j))
            groups[rank].append(expert)
            loads[rank] += train[expert]
        mapping[layer] = groups
    return mapping


def validate(mapping, layers):
    if set(mapping) != set(layers):
        raise ValueError('placement layer inventory mismatch')
    for groups in mapping.values():
        if (len(groups) != 8 or any(len(group) != 64 for group in groups)
                or sorted(expert for group in groups for expert in group) != list(range(512))):
            raise ValueError('invalid placement')


def summary(values):
    values = sorted(values)
    return {'count': len(values), 'p50': statistics.median(values),
            'p95': values[int(.95 * (len(values) - 1))],
            'p99': values[int(.99 * (len(values) - 1))], 'max': max(values)}


def evaluate(counts, layers, steps, placements):
    results = []
    for node in range(2):
        baseline, measured = [], {name: [] for name in placements}
        for step in sorted(steps):
            for layer in layers:
                v = counts[node, step, layer]
                mean = sum(v) / 8
                if not mean:
                    raise ValueError('empty layer routing')
                baseline.append(max(sum(v[i * 64:(i + 1) * 64]) for i in range(8)) / mean)
                for name, mapping in placements.items():
                    measured[name].append(max(sum(v[i] for i in group)
                                              for group in mapping[layer]) / mean)
        out = {'node': node, 'original': summary(baseline)}
        for name, values in measured.items():
            out[name] = {**summary(values), 'improved_layer_steps': sum(a < b for a, b in zip(values, baseline))}
        results.append(out)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--four-k-root', type=Path, required=True)
    parser.add_argument('--two-k-layout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    train, heldout = {2, 3}, set(range(4, 61))
    counts, layers, hashes = read_counts(args.four_k_root, train | heldout)
    two_k_data = args.two_k_layout.read_bytes()
    two_k = json.loads(two_k_data)['expert_mapping_hypothesis']
    four_k = fit(counts, layers, train)
    for mapping in (two_k, four_k):
        validate(mapping, layers)
    out = {'train_steps': sorted(train), 'heldout_steps': sorted(heldout), 'world_size': 16,
           'ep': 8, 'num_experts': 512, 'inputs_sha256': hashes,
           'two_k_layout_sha256': hashlib.sha256(two_k_data).hexdigest(),
           'results': evaluate(counts, layers, heldout, {'two_k': two_k, 'four_k': four_k}),
           'expert_mapping_hypothesis': four_k,
           'limitations': 'Physical assignments include padding, GA summed; repeated fixed small sample, '
                          'not independent generalization, kernel/communication/latency/MFU.'}
    args.output.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: out[k] for k in ('train_steps', 'heldout_steps', 'results', 'limitations')}, indent=2))


if __name__ == '__main__':
    main()
