#!/usr/bin/env python3
"""Compare completed per-rank 2K/4K native real-data audits; no MFU inference."""
import argparse
import json
from pathlib import Path


def read_rank(root, rank, expected_sequence):
    path = root / f'rank{rank:02d}.jsonl'
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if not rows or rows[0].get('event') != 'start' or rows[0].get('rank') != rank:
        raise ValueError(f'{path}: invalid start')
    if rows[0].get('sequence_length') != expected_sequence or rows[0].get('world_size') != 16:
        raise ValueError(f'{path}: invalid geometry')
    if rows[-1] != {'event': 'complete', 'rank': rank, 'steps': rows[0]['steps']}:
        raise ValueError(f'{path}: missing completion or failure')
    updates = rows[1:-1]
    if [r.get('step') for r in updates] != list(range(1, rows[0]['steps'] + 1)):
        raise ValueError(f'{path}: missing or duplicate updates')
    packs = [pack for row in updates for pack in row['packs']]
    if len(packs) != rows[0]['steps'] * rows[0]['ga']:
        raise ValueError(f'{path}: wrong pack count')
    return {'start': rows[0], 'packs': packs,
            'samples': [sample for pack in packs for sample in pack['samples']]}


def compare(base, candidate):
    report = {'scope': 'common real fixed-mode Action58 sample prefix per rank; no gradient or throughput claim',
              'ranks': [], 'ok': True}
    for rank in range(16):
        left, right = read_rank(base, rank, 2048), read_rank(candidate, rank, 4096)
        a, b = left['samples'], right['samples']
        matched = min(len(a), len(b))
        if not matched:
            raise ValueError(f'rank {rank}: empty common prefix')
        mismatches = [i for i in range(matched) if a[i] != b[i]]
        if mismatches:
            report['ok'] = False
        def totals(record):
            packs = record['packs']
            return {'packs': len(packs), 'samples': len(record['samples']),
                    'valid': sum(p['valid_tokens'] for p in packs),
                    'padding': sum(p['padding_tokens'] for p in packs),
                    'ce': sum(p['ce'] for p in packs), 'mtp': sum(p['mtp'] for p in packs),
                    'image_patches': sum(p['image_patches'] for p in packs)}
        report['ranks'].append({'rank': rank, 'common_prefix_samples': matched,
                                'mismatch_indexes_first10': mismatches[:10],
                                'base': totals(left), 'candidate': totals(right)})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.base, args.candidate)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
