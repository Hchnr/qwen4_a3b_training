"""Compare update boundaries of rank-local greedy packing on redacted lengths.

This is only an offline geometry simulation, not a real loader, gradient,
timing, or MFU test. Sample identities and lengths are never printed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from .flash_next_simulate_packing import _lengths, _sha256
else:
    from flash_next_simulate_packing import _lengths, _sha256


def _pack_endpoints(lengths: list[int], budget: int) -> list[int]:
    if type(budget) is not int or budget <= 0:
        raise ValueError('budget must be a positive integer')
    ends: list[int] = []
    used = 0
    for index, length in enumerate(lengths):
        if type(length) is not int or not 0 < length <= budget:
            raise ValueError('invalid sample length for budget')
        if used and used + length > budget:
            ends.append(index)
            used = 0
        used += length
    if used:
        ends.append(len(lengths))
    return ends


def compare(ranks: list[list[int]], small: int, big: int, ga: int) -> dict:
    if type(ga) is not int or ga < 1 or big != small * ga:
        raise ValueError('big must equal small times GA')
    if not ranks or any(not rank for rank in ranks):
        raise ValueError('rank sample sequences must not be empty')
    total_small_updates = total_big_updates = paired = matching = complete_pairs = 0
    for lengths in ranks:
        short_ends = _pack_endpoints(lengths, small)
        long_ends = _pack_endpoints(lengths, big)
        # Incomplete final short updates are dropped rather than misreported as GA updates.
        short_updates = [short_ends[i] for i in range(ga - 1, len(short_ends), ga)]
        total_small_updates += len(short_updates)
        total_big_updates += len(long_ends)
        n = min(len(short_updates), len(long_ends))
        paired += n
        short_start = long_start = 0
        for short_end, long_end in zip(short_updates[:n], long_ends[:n], strict=True):
            complete_pairs += 1
            matching += (short_start == long_start and short_end == long_end)
            short_start, long_start = short_end, long_end
    return {'rank_count': len(ranks), 'small_budget': small, 'ga_small': ga,
            'big_budget': big, 'ga_big': 1, 'small_complete_updates': total_small_updates,
            'big_packs_including_tail': total_big_updates, 'paired_update_positions': paired,
            'same_sample_interval': matching, 'different_sample_interval': complete_pairs - matching,
            'method': 'ordered per-rank greedy packing; compare start/end sample offsets by update index',
            'limitations': 'sample-length simulation only; short incomplete final GA dropped, long tail retained; '
                           'not actual loader alignment, content equality, model equivalence or throughput'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--first', type=int, default=10)
    parser.add_argument('--last', type=int, default=59)
    parser.add_argument('--trace-ga', type=int, default=4)
    parser.add_argument('--small', type=int, default=2048)
    parser.add_argument('--big', type=int, default=4096)
    parser.add_argument('--ga', type=int, default=2)
    args = parser.parse_args()
    if args.first < 1 or args.last < args.first or args.trace_ga < 1:
        parser.error('invalid trace window')
    ranks, original = _lengths(args.archive, args.first, args.last, args.trace_ga)
    result = compare(ranks, args.small, args.big, args.ga)
    result.update({'archive_sha256': _sha256(args.archive), 'first': args.first,
                   'last': args.last, 'original_trace_packs': original})
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
