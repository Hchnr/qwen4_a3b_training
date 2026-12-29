#!/usr/bin/env python3
"""Summarize saved aligned-tensor error metrics; never issue a gate PASS."""
import argparse
import json
import math
from pathlib import Path


def quantile(values, q):
    values = sorted(values)
    if not values:
        raise ValueError('empty population')
    position = (len(values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def describe(values):
    return {'n': len(values), 'p50': quantile(values, .5),
            'p95': quantile(values, .95), 'max': max(values)}


def summarize_group(reference, other, names):
    if not names:
        raise ValueError('missing metric group')
    metrics = [other[name] for name in names]
    if any(m['reference_nonfinite'] or m['candidate_nonfinite'] for m in metrics):
        raise ValueError('nonfinite input')
    denominator = sum(m['reference_l2'] ** 2 for m in metrics)
    # Per-tensor relative_l2 uses max(reference_l2, 1e-30) in the gate.
    numerator = sum((m['relative_l2'] * max(m['reference_l2'], 1e-30)) ** 2 for m in metrics)
    rel = [m['relative_l2'] for m in metrics]
    paired = [other[n]['relative_l2'] - reference[n]['relative_l2'] for n in names]
    return {'whole_relative_l2': math.sqrt(numerator) / max(math.sqrt(denominator), 1e-30),
            'tensor_relative_l2': describe(rel),
            'tensor_delta_relative_l2_vs_BA': describe(paired),
            'tensor_delta_positive': sum(v > 0 for v in paired),
            'exceeds_preregistered_count': sum(not m['within_1p5pct_plus_1e-8_rms'] for m in metrics)}


def summarize_file(path):
    d = json.loads(path.read_text())
    if d['status'] != 'INCONCLUSIVE_DIAGNOSTIC' or not all(d['rng_equal'].values()):
        raise ValueError(f'unexpected status or RNG mismatch: {path}')
    comparisons = d['comparisons']
    if set(comparisons) != {'B/A', 'C/A', 'D/A', 'D/B', 'D/C'}:
        raise ValueError(f'incomplete comparisons: {path}')
    names = set(comparisons['B/A'])
    if any(set(x) != names for x in comparisons.values()):
        raise ValueError(f'tensor keys mismatch: {path}')
    result = {'seed': d['seed'], 'rank': d['rank'], 'rng_equal': True,
              'baseline_within_preregistered_limit': d['baseline_within_preregistered_limit'], 'updates': {}}
    for update in range(d['updates']):
        groups = {}
        for kind in ('grad', 'output', 'weight', 'master', 'exp_avg', 'exp_avg_sq'):
            if kind == 'output':
                selected = sorted(n for n in names if n.startswith(f'{update}/') and n.endswith('/output'))
            else:
                selected = sorted(n for n in names if n.startswith(f'{update}/{kind}/'))
            groups[kind] = {pair: summarize_group(comparisons['B/A'], comparisons[pair], selected)
                            for pair in ('B/A', 'C/A', 'D/B')}
        result['updates'][str(update)] = groups
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('gate_results', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.gate_results.glob('rank-*-seed-*.json'))
    rows = [summarize_file(path) for path in paths]
    expected = {(rank, seed) for rank in (0, 1) for seed in (143, 144, 145)}
    if {(x['rank'], x['seed']) for x in rows} != expected or len(rows) != len(expected):
        raise ValueError('requires exactly both ranks and all preregistered seeds')
    result = {'status': 'INCONCLUSIVE_DIAGNOSTIC', 'files': [str(p) for p in paths],
              'note': ('Gradient whole_relative_l2 reconstructs norm from stored per-tensor same-coordinate metrics. '
                       'Delta is pairwise difference of tensor relative L2 values, not a pointwise gradient difference. '
                       'Fixed lane order and native instability preclude a gate verdict.'), 'results': rows}
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')


if __name__ == '__main__':
    main()
