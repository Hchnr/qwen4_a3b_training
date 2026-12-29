#!/usr/bin/env python3
"""Estimate packing efficiency from previously committed sample lengths.

Independent greedy packing per rank; no data, preprocessing or model is run.
Changing context length may change preprocessing, model paths, memory and
performance. A last partially filled pack is included for each rank.
"""
import argparse
import hashlib
import json
from pathlib import Path


def greedy_packed_segments(lengths, capacity):
    if type(capacity) is not int or capacity < 1 or not lengths:
        raise ValueError('positive capacity and nonempty lengths required')
    packs = []
    used = 0
    segments = []
    for n in lengths:
        if type(n) is not int or not 1 <= n <= capacity:
            raise ValueError('sample length exceeds the budget or is invalid')
        if used and used + n > capacity:
            packs.append(segments)
            segments = []
            used = 0
        segments.append(n)
        used += n
    if used:
        packs.append(segments)
    return packs


def greedy_packs(lengths, capacity):
    return [sum(group) for group in greedy_packed_segments(lengths, capacity)]


def probe(roots, first, last, ga, ranks_per_node, capacity, dense_segment_limit=None):
    if not roots or first < 1 or last < first or ga < 1 or ranks_per_node < 1:
        raise ValueError('invalid window or topology')
    if dense_segment_limit is not None and (type(dense_segment_limit) is not int or dense_segment_limit < 1):
        raise ValueError('dense segment limit must be a positive integer')
    total = {'samples': 0, 'tokens': 0, 'old_packs': 0, 'old_capacity': 0,
             'new_packs': 0, 'new_capacity': 0, 'last_pack_padding': 0}
    hashes = {}
    for node, root in enumerate(roots):
        for rank in range(node * ranks_per_node, (node + 1) * ranks_per_node):
            path = root / 'trace' / f'dp_rank_{rank:05d}.jsonl'
            data = path.read_bytes(); hashes[str(path)] = hashlib.sha256(data).hexdigest()
            rows = [json.loads(line) for line in data.splitlines() if line]
            rows = [x for x in rows if first <= x['iteration'] <= last]
            expected = {(step, slot) for step in range(first, last + 1)
                        for slot in range((step - 1) * ga, step * ga)}
            if len(rows) != len(expected) or {(x['iteration'], x['global_id']) for x in rows} != expected:
                raise ValueError('missing or duplicate rank/microbatch trace')
            rows.sort(key=lambda row: (row['iteration'], row['global_id']))
            lengths = []
            for row in rows:
                if row['rank'] != rank:
                    raise ValueError('rank mismatch')
                samples = [s['sequence_length'] for s in row['samples']]
                if not samples or sum(samples) != row['sequence_length']:
                    raise ValueError('sample lengths differ from committed nonpadding count')
                physical = row['physical_sequence_length']
                if type(physical) is not int or physical < row['sequence_length']:
                    raise ValueError('invalid physical length')
                lengths.extend(samples)
                total['old_packs'] += 1; total['old_capacity'] += physical
            groups = greedy_packed_segments(lengths, capacity)
            new = [sum(group) for group in groups]
            if dense_segment_limit is not None:
                total.setdefault('all_physical_segments_within_limit', 0)
                for group, used in zip(groups, new, strict=True):
                    physical = group + ([capacity - used] if used < capacity else [])
                    total['all_physical_segments_within_limit'] += max(physical) <= dense_segment_limit
            total['samples'] += len(lengths); total['tokens'] += sum(lengths)
            total['new_packs'] += len(new); total['new_capacity'] += len(new) * capacity
            total['last_pack_padding'] += capacity - new[-1]
    total['old_fill_percent'] = 100 * total['tokens'] / total['old_capacity']
    total['new_simulated_fill_percent'] = 100 * total['tokens'] / total['new_capacity']
    if dense_segment_limit is not None:
        total['dense_segment_limit'] = dense_segment_limit
    return {'window': [first, last], 'totals': total, 'rank_files_sha256': hashes,
            'limitations': ['offline simulation of committed sample lengths including final rank-local partial packs',
                            'fixed repeated samples do not represent other datasets',
                            'not a real 4K data preprocessing, memory, attention or throughput test']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node-training', action='append', type=Path, required=True)
    p.add_argument('--first', type=int, required=True); p.add_argument('--last', type=int, required=True)
    p.add_argument('--ga', type=int, required=True); p.add_argument('--capacity', type=int, required=True)
    p.add_argument('--ranks-per-node', type=int, default=8)
    p.add_argument('--dense-segment-limit', type=int,
                   help='count packs where every physical segment, including padding, is within this limit')
    a = p.parse_args()
    print(json.dumps(probe(a.node_training, a.first, a.last, a.ga, a.ranks_per_node, a.capacity,
                           a.dense_segment_limit),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
