#!/usr/bin/env python3
"""Compare captured MFSDP hook sequences; no inference about collective safety.

Inputs are the 16 independently captured rank_*.json snapshots, possibly copied
from both node-local output directories. Positive-budget lookahead reproduces the
pinned Python scheduler's event/count arithmetic, not CUDA allocation or traffic.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

KINDS = {'PRE_FORWARD', 'PRE_BACKWARD', 'POST_ACCUMULATE_GRAD'}
WEIGHTS = {'PRE_FORWARD', 'PRE_BACKWARD'}


def load_inputs(paths):
    records = {}
    for path in paths:
        data = path.read_bytes()
        record = json.loads(data)
        rank, world = record.get('rank'), record.get('world_size')
        if (record.get('schema_version') != 1 or type(rank) is not int
                or type(world) is not int or world <= 0 or not 0 <= rank < world
                or record.get('iteration') != 1 or record.get('prefetch_order') != 'RECORDED'):
            raise ValueError(f'invalid snapshot header: {path}')
        if rank in records:
            raise ValueError(f'duplicate rank {rank}')
        events = record.get('events')
        if not isinstance(events, list) or not events:
            raise ValueError(f'empty event list: {path}')
        for e in events:
            if (not isinstance(e, dict) or not isinstance(e.get('name'), str)
                    or e.get('kind') not in KINDS or type(e.get('parameter_elements')) is not int
                    or e['parameter_elements'] < 0):
                raise ValueError(f'invalid event: {path}')
        records[rank] = (record, hashlib.sha256(data).hexdigest())
    if not records:
        raise ValueError('no input snapshots')
    worlds = {r['world_size'] for r, _ in records.values()}
    if len(worlds) != 1 or set(records) != set(range(next(iter(worlds)))):
        raise ValueError('expected exactly one snapshot for each WORLD rank')
    return records


def signature(event):
    return event['name'], event['kind'], event['parameter_elements']


def summarize_lookahead(events, budget):
    # The pinned scheduler scans from the current cursor to the trace end, never
    # wraps it, ignores post-accumulate events and subtracts whole unit counts.
    candidates = [(i, e) for i, e in enumerate(events) if e['kind'] in WEIGHTS]
    counts = Counter()
    max_sum = 0
    max_example = None
    for j, (index, current) in enumerate(candidates):
        remaining = budget
        picked = []
        for _, future in candidates[j + 1:]:
            if remaining is not None and remaining <= 0:
                break
            picked.append(future)
            if remaining is None:
                break
            remaining -= future['parameter_elements']
        counts[len(picked)] += 1
        total = sum(e['parameter_elements'] for e in picked)
        if total > max_sum:
            max_sum = total
            max_example = {'event_index': index, 'current': signature(current),
                           'successors': [signature(e) for e in picked]}
    return {'successor_count_histogram': dict(sorted(counts.items())),
            'largest_scheduled_elements_sum': max_sum,
            'largest_scheduled_example': max_example}


def analyze(records, budgets):
    base = [signature(e) for e in records[0][0]['events']]
    ranks = {}
    for rank, (record, digest) in sorted(records.items()):
        events = record['events']
        sig = [signature(e) for e in events]
        mismatch = next((i for i, (a, b) in enumerate(zip(base, sig)) if a != b), None)
        if mismatch is None and len(base) != len(sig):
            mismatch = min(len(base), len(sig))
        ranks[str(rank)] = {'sha256': digest, 'event_count': len(sig),
                            'matches_rank0': mismatch is None, 'first_mismatch_index': mismatch,
                            'lookahead': {str(b): summarize_lookahead(events, b) for b in budgets}}
    return {'schema_version': 1, 'ranks': ranks,
            'all_events_match_rank0': all(r['matches_rank0'] for r in ranks.values()),
            'limitations': ['Hook metadata is not a CUDA timeline, collective trace, or memory peak.',
                            'Matching full traces do not prove process-group collective compatibility.',
                            'Different full traces do not prove a collective mismatch across disjoint groups.',
                            'Lookahead sums may double-count repeated or already-gathered units and are not bytes.',
                            'One recorded update does not prove later data-dependent execution order.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', type=Path, nargs='+')
    parser.add_argument('--budgets', type=int, nargs='*', default=[0, 128_000_000, 350_000_000])
    args = parser.parse_args()
    if any(b < 0 for b in args.budgets):
        parser.error('budgets must be nonnegative')
    print(json.dumps(analyze(load_inputs(args.snapshots), [None] + args.budgets), indent=2))


if __name__ == '__main__':
    main()
