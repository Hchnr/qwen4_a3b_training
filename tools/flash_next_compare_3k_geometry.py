"""Compare two node-local 3K trace geometries without exposing sample contents.

This checks ordered geometry and loss denominators only. The research trace does
not retain the original tensors or their hashes, so a match cannot prove that
inputs, labels, masks, or pixels were identical.
"""
import argparse
import json
from pathlib import Path

FIELDS = ('sequence_length', 'physical_sequence_length', 'padding_tokens',
          'supervised_tokens', 'grid', 'segment_lengths', 'vision_tokens',
          'samples', 'local_loss_tokens', 'mtp_loss_tokens', 'qsa_loss_queries')


def read(root, rank, first, last):
    path = Path(root) / 'trace' / f'dp_rank_{rank:05d}.jsonl'
    rows = {step: [] for step in range(first, last + 1)}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row.get('iteration')
            if step not in rows:
                continue
            if row.get('rank') != rank or any(key not in row for key in FIELDS):
                raise ValueError('trace rank or fields rejected')
            rows[step].append(tuple(row[key] for key in FIELDS))
    if any(len(batch) != 2 for batch in rows.values()):
        raise ValueError('expected exactly two microbatches per step')
    return rows


def compare(before, after, ranks, first, last):
    if not 1 <= first <= last <= 60 or not ranks or len(set(ranks)) != len(ranks):
        raise ValueError('rank or window rejected')
    pairs = mismatches = 0
    for rank in ranks:
        a, b = read(before, rank, first, last), read(after, rank, first, last)
        for step in range(first, last + 1):
            for old, new in zip(a[step], b[step], strict=True):
                pairs += 1
                mismatches += old != new
    return {'pairs': pairs, 'mismatches': mismatches, 'match': mismatches == 0,
            'scope': 'ordered trace geometry and loss counts only; not input tensor identity'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--before', required=True); p.add_argument('--after', required=True)
    p.add_argument('--rank-start', type=int, required=True); p.add_argument('--rank-end', type=int, required=True)
    p.add_argument('--first', type=int, required=True); p.add_argument('--last', type=int, required=True)
    a = p.parse_args()
    if not 0 <= a.rank_start < a.rank_end <= 16: raise ValueError('rank range rejected')
    print(json.dumps(compare(a.before, a.after, range(a.rank_start, a.rank_end), a.first, a.last), sort_keys=True))

if __name__ == '__main__': main()
