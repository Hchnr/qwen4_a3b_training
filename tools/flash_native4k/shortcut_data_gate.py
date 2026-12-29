#!/usr/bin/env python3
"""Bind the opt-in packed-QSA experiment to 60 steps of identical data.

This is a data/branch-eligibility gate, not a model, gradient, GPU or MFU test.
Both input trees must come from independently completed WORLD16 data audits.
"""
import argparse
import json
from pathlib import Path

from native4k_admission import manifest, read_rank, verify_files

BASE_FINGERPRINT = '5f82e1f9e7b836287576ef53f2d62dd5c6c82e3d254f0e1fbcae08a041802a7d'
SHORTCUT_FINGERPRINT = 'fd021b7a187c9a1f46163dbe27a134f36fdf1d7e0e4232310e563509f2c303cd'
STEPS = 60
BLOCK = 4
BUDGET_BLOCKS = 512


def node_root(root, node, expected_sha):
    node_dir = root / f'node{node}'
    entries = manifest(root / f'node{node}-manifest.sha256', expected_sha)
    required = {'./exit'} | {f'./results/rank{rank:02d}.jsonl'
                             for rank in range(node * 8, node * 8 + 8)}
    if not required.issubset(entries):
        raise ValueError(f'node{node}: missing data audit files')
    verify_files(node_dir, entries)
    if (node_dir / 'exit').read_text().strip() != '0':
        raise ValueError(f'node{node}: data audit did not exit successfully')
    return node_dir


def check(baseline, shortcut, baseline_shas, shortcut_shas):
    roots_a = [node_root(baseline, n, baseline_shas[n]) for n in (0, 1)]
    roots_b = [node_root(shortcut, n, shortcut_shas[n]) for n in (0, 1)]
    grouped = [[] for _ in range(STEPS)]
    max_physical_segment = 0
    for rank in range(16):
        start_a, updates_a, _ = read_rank(roots_a[rank // 8], 'candidate', rank,
                                          max_steps=STEPS, expected_fingerprint=BASE_FINGERPRINT)
        start_b, updates_b, _ = read_rank(roots_b[rank // 8], 'candidate', rank,
                                          max_steps=STEPS, expected_fingerprint=SHORTCUT_FINGERPRINT)
        if start_a['steps'] != STEPS or start_b['steps'] != STEPS:
            raise ValueError(f'rank{rank}: both audits must contain exactly 60 steps')
        a, b = dict(start_a), dict(start_b)
        del a['settings_fingerprint'], b['settings_fingerprint']
        if a != b or updates_a != updates_b:
            raise ValueError(f'rank{rank}: shortcut data, geometry or loss denominators differ')
        for step, update in enumerate(updates_b):
            # GA=1 is checked by read_rank. Include padding segments: the main
            # attention covers all physical tokens, not just supervised rows.
            lengths = update['packs'][0]['segment_lengths']
            max_physical_segment = max(max_physical_segment, *lengths)
            grouped[step].append((all(n // BLOCK <= BUDGET_BLOCKS for n in lengths),
                                  update['packs'][0], update['global_counts']))
    eligible = 0
    for step, entries in enumerate(grouped, 1):
        choices = [entry[0] for entry in entries]
        if len(choices) != 16 or not all(choices):
            # Refuse an untested or rank-divergent branch in this benchmark.
            # The model implementation itself still falls back on long inputs.
            raise ValueError(f'step {step}: not all 16 ranks satisfy shortcut geometry')
        eligible += sum(choices)
        totals = [0] * 15
        for _, pack, _ in entries:
            for j, count in enumerate([pack['ce'], pack['mtp'], *pack['qsa']]):
                if type(count) is not int or count < 0:
                    raise ValueError(f'step {step}: invalid loss denominator')
                totals[j] += count
        if not totals[0] or any(counts != totals for _, _, counts in entries):
            raise ValueError(f'step {step}: WORLD loss denominators disagree')
    return {'status': 'PASS', 'world_size': 16, 'steps': STEPS, 'packs': eligible,
            'max_physical_segment': max_physical_segment,
            'scope': 'matching fixed-source CPU data and geometric eligibility only',
            'actual_shortcut_execution': 'NOT_TESTED', 'gradient_equivalence': 'NOT_TESTED',
            'gpu_memory': 'NOT_TESTED', 'training_authorization': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--shortcut-root', type=Path, required=True)
    for label in ('baseline', 'shortcut'):
        for node in (0, 1):
            parser.add_argument(f'--{label}-node{node}-sha256', required=True)
    args = parser.parse_args()
    hashes = {label: [getattr(args, f'{label}_node{n}_sha256') for n in (0, 1)]
              for label in ('baseline', 'shortcut')}
    print(json.dumps(check(args.baseline_root, args.shortcut_root,
                           hashes['baseline'], hashes['shortcut']), sort_keys=True))


if __name__ == '__main__':
    main()
