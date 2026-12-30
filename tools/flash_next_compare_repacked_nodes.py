"""Compare per-step per-node multisets when repacking moves samples across ranks.

Consumes the same private Action58 trace format and per-sample identity/content
checks as flash_next_compare_repacked_steps. It conservatively requires the
original per-occurrence identifiers, source cursor fields and content hashes
to remain unchanged when an occurrence moves to a different rank. Identifiers
renumbered by a new scheduler can therefore cause a false negative. The caller
must independently verify that contiguous rank groups describe actual nodes.
Only aggregate counts are printed. The check does not establish future RNG
state, distributed loss, gradients, scheduler semantics, or MFU.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .flash_next_compare_repacked_steps import read_window
else:
    from flash_next_compare_repacked_steps import read_window


def compare_node_multisets(base, candidate, *, world, node_size, first, last):
    if (type(world) is not int or type(node_size) is not int or world < 1 or node_size < 1
            or world % node_size or type(first) is not int or type(last) is not int
            or first < 1 or last < first):
        raise ValueError('invalid node topology or step window')
    expected = {(rank, step) for rank in range(world) for step in range(first, last + 1)}
    if set(base) != expected or set(candidate) != expected:
        raise ValueError('rank/step coverage differs or is incomplete')
    matched = 0
    sample_totals = [0, 0]
    for step in range(first, last + 1):
        for start in range(0, world, node_size):
            counts = []
            totals = []
            for source in (base, candidate):
                rows = [source[rank, step] for rank in range(start, start + node_size)]
                counts.append(Counter(sample for row in rows for sample in row['samples']))
                totals.append(tuple(sum(row[key] for row in rows)
                                    for key in ('nonpadding', 'supervised', 'vision')))
            sample_totals[0] += sum(counts[0].values())
            sample_totals[1] += sum(counts[1].values())
            matched += counts[0] == counts[1] and totals[0] == totals[1]
    groups = (world // node_size) * (last - first + 1)
    return {'status': 'PASS' if matched == groups else 'DIFFERENT',
            'node_steps': groups, 'matched_node_steps': matched,
            'different_node_steps': groups - matched,
            'baseline_samples': sample_totals[0], 'candidate_samples': sample_totals[1],
            'topology': f'contiguous rank groups of {node_size}; actual node mapping must be independently verified',
            'scope': 'per-node per-update sample occurrence multiset with identity/content hashes and counts; '
                     'not per-rank order, model equivalence, scheduler, cursor recovery, throughput or MFU'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--world', type=int, default=16)
    parser.add_argument('--node-size', type=int, default=8)
    parser.add_argument('--baseline-ga', type=int, required=True)
    parser.add_argument('--candidate-ga', type=int, required=True)
    parser.add_argument('--baseline-budget', type=int, required=True)
    parser.add_argument('--candidate-budget', type=int, required=True)
    args = parser.parse_args()
    common = {'first': args.first, 'last': args.last, 'world': args.world}
    base = read_window(args.baseline, ga=args.baseline_ga, budget=args.baseline_budget, **common)
    candidate = read_window(args.candidate, ga=args.candidate_ga, budget=args.candidate_budget, **common)
    result = compare_node_multisets(base, candidate, node_size=args.node_size, **common)
    print(json.dumps(result, sort_keys=True))
    return int(result['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
