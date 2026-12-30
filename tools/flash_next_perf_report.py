"""Validate and summarize independently collected Flash-Next host probe files.

Copy each node's rank files to one unique local directory, without renaming or
overwriting rank files. This tool rejects missing/duplicate ranks or iterations;
it reports nested host elapsed times only and never estimates MFU or GPU time.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def summarize(files, *, world_size, first, last):
    if world_size < 1 or first < 0 or last < first:
        raise ValueError('invalid expected world size or window')
    expected = {(rank, iteration) for rank in range(world_size) for iteration in range(first, last + 1)}
    observed, file_hashes, probe_hashes = {}, {}, set()
    for path in files:
        path = Path(path)
        data = path.read_bytes()
        file_hashes[str(path)] = hashlib.sha256(data).hexdigest()
        for line_no, line in enumerate(data.splitlines(), 1):
            row = json.loads(line)
            key = (row['rank'], row['iteration_arg'])
            if row.get('schema') != 1 or row.get('clock') != 'perf_counter_ns':
                raise ValueError(f'invalid schema or clock in {path}:{line_no}')
            if key not in expected or key in observed:
                raise ValueError(f'unexpected or duplicate rank/iteration {key}')
            if row.get('status') != 'returned':
                raise ValueError(f'train_step did not return for {key}')
            if type(row.get('train_step_host_ns')) is not int or row['train_step_host_ns'] < 0:
                raise ValueError(f'invalid train step duration for {key}')
            sha = row.get('probe_sha256')
            if not isinstance(sha, str) or len(sha) != 64:
                raise ValueError(f'missing probe hash for {key}')
            probe_hashes.add(sha)
            for stage, value in row['stages'].items():
                if (not isinstance(stage, str) or type(value.get('calls')) is not int or value['calls'] < 1
                        or type(value.get('host_ns')) is not int or value['host_ns'] < 0):
                    raise ValueError(f'invalid stage for {key}')
            observed[key] = row
    missing = sorted(expected - observed.keys())
    if missing or len(probe_hashes) != 1:
        raise ValueError(f'missing rank/iterations={missing}; probe hashes={sorted(probe_hashes)}')
    stages = sorted({stage for row in observed.values() for stage in row['stages']})
    summary = {}
    for stage in stages:
        present = [row['stages'][stage] for row in observed.values() if stage in row['stages']]
        summary[stage] = {'rank_steps_observed': len(present), 'rank_steps_expected': len(expected),
                          'host_seconds_p50': statistics.median(v['host_ns'] for v in present) / 1e9,
                          'host_seconds_max': max(v['host_ns'] for v in present) / 1e9,
                          'calls_min': min(v['calls'] for v in present),
                          'calls_max': max(v['calls'] for v in present)}
    callback_windows = [row['callback_window_host_ns'] for row in observed.values()]
    previous_intervals = [row['since_previous_callback_start_ns'] for row in observed.values()
                          if row.get('previous_callback_iteration') == row['iteration_arg'] - 1
                          and type(row.get('since_previous_callback_start_ns')) is int]
    return {'schema': 1, 'world_size': world_size, 'iteration_first': first, 'iteration_last': last,
            'probe_sha256': next(iter(probe_hashes)), 'source_sha256': file_hashes,
            'rank_steps': len(observed),
            'train_step_host_seconds_p50': statistics.median(row['train_step_host_ns'] for row in observed.values()) / 1e9,
            'train_step_host_seconds_max': max(row['train_step_host_ns'] for row in observed.values()) / 1e9,
            'callback_window_host_seconds_p50': statistics.median(callback_windows) / 1e9,
            'callback_window_host_seconds_max': max(callback_windows) / 1e9,
            'previous_callback_start_interval_count': len(previous_intervals),
            'previous_callback_start_interval_seconds_p50': (statistics.median(previous_intervals) / 1e9
                                                              if previous_intervals else None),
            'previous_callback_start_interval_seconds_max': (max(previous_intervals) / 1e9
                                                              if previous_intervals else None),
            'stages': summary, 'warning': 'Nested host wall times, not additive and not GPU execution times; '
            'returned train_step alone does not prove an optimizer update or full-run success. '
            'Each start-to-start interval describes the previous iteration, including its callback and logging.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world-size', type=int, required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.files, world_size=args.world_size, first=args.first, last=args.last),
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
