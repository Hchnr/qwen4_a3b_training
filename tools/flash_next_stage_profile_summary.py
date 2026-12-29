#!/usr/bin/env python3
"""Summarize opt-in Flash-Next update staging clocks without merging node clocks."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def _percentile(values, fraction):
    items = sorted(values)
    position = fraction * (len(items) - 1)
    lo, hi = int(position), min(int(position) + 1, len(items) - 1)
    return items[lo] + (items[hi] - items[lo]) * (position - lo)


def _stats(values):
    return {'n': len(values), 'p50_ms': statistics.median(values),
            'p95_ms': _percentile(values, .95), 'max_ms': max(values)}


def read_samples(paths, *, world_size, first, last, ga):
    if min(world_size, first, ga) < 1 or last < first:
        raise ValueError('invalid world size, step window or GA')
    records, inputs = {}, {}
    for path in paths:
        data = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(data).hexdigest()
        file_rank = None
        for line in data.splitlines():
            record = json.loads(line)
            if record.get('schema') != 1 or record.get('clock') != 'perf_counter_ns_node_local':
                raise ValueError('unsupported trace format')
            rank, step = record['rank'], record['iteration']
            if type(rank) is not int or type(step) is not int or not 0 <= rank < world_size:
                raise ValueError('invalid rank or iteration')
            if file_rank is None:
                file_rank = rank
            if file_rank != rank:
                raise ValueError('one file must contain only one rank')
            if not first <= step <= last:
                continue
            key = (rank, step)
            if key in records:
                raise ValueError(f'duplicate trace {key}')
            start, reduce, returned, host, staged, finish = (record[k] for k in
                ('started_ns', 'reduce_started_ns', 'reduce_returned_ns', 'host_result_ns',
                 'staging_finished_ns', 'finished_ns'))
            if any(type(x) is not int for x in (start, reduce, returned, host, staged, finish)) or not (
                    start <= reduce <= returned <= host <= staged <= finish):
                raise ValueError(f'invalid stage timestamps {key}')
            batches = record['microbatches']
            if len(batches) != ga:
                raise ValueError(f'invalid microbatch count {key}')
            last_count = start
            fetch, validate, count, consume_hold, end_hold = [], [], [], [], []
            for batch in batches:
                f0, f1, v1, c1, consumed = (batch[k] for k in
                    ('fetch_started_ns', 'fetch_finished_ns', 'validation_finished_ns',
                     'count_finished_ns', 'consumed_ns'))
                if any(type(x) is not int for x in (f0, f1, v1, c1, consumed)) or not (
                        last_count <= f0 <= f1 <= v1 <= c1 <= reduce <= staged <= consumed <= finish):
                    raise ValueError(f'invalid microbatch timestamps {key}')
                last_count = c1
                fetch.append(f1 - f0); validate.append(v1 - f1); count.append(c1 - v1)
                consume_hold.append(consumed - f1); end_hold.append(finish - f1)
            records[key] = {
                'fetch_ns': sum(fetch), 'validation_ns': sum(validate), 'count_ns': sum(count),
                'post_count_setup_ns': reduce - last_count,
                'reduce_submit_ns': returned - reduce, 'host_result_wait_ns': host - returned,
                'reduce_and_host_ns': host - reduce, 'staging_ns': staged - start,
                'max_hold_to_consumed_ns': max(consume_hold), 'max_hold_to_finish_ns': max(end_hold),
            }
    expected = {(rank, step) for rank in range(world_size) for step in range(first, last + 1)}
    if set(records) != expected:
        missing = sorted(expected - set(records))
        raise ValueError(f'incomplete rank/step coverage; first missing: {missing[:10]}')
    metrics = {}
    for name in next(iter(records.values())):
        local = [row[name] / 1e6 for row in records.values()]
        step_max = [max(records[(rank, step)][name] for rank in range(world_size)) / 1e6
                    for step in range(first, last + 1)]
        metrics[name[:-3] + '_ms'] = {'rank_steps': _stats(local), 'per_step_max_rank': _stats(step_max)}
    return {'window': [first, last], 'world_size': world_size, 'ga': ga,
            'inputs_sha256': inputs, 'metrics': metrics,
            'limitations': ['CPU perf_counter within each rank; rank clocks are not compared.',
               'fetch includes whatever next(loader) performs, including cache and synchronous decoding.',
               'collective call can return before GPU completion; subsequent host result includes queued work, '
               'rank skew, reduction and device-to-host wait.',
               'staging is before forward and is not Megatron batch-generator time.',
               'buffer hold ends at successful finish_update, not actual tensor deallocation.',
               'local per-step maxima are descriptive, not necessarily the critical path.',
               'profiling adds host clocks and one local JSONL write per recorded update.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world-size', type=int, required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--ga', type=int, required=True)
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps(read_samples(args.paths, world_size=args.world_size, first=args.first,
                                  last=args.last, ga=args.ga), indent=2))


if __name__ == '__main__':
    main()
