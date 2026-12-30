"""Relate b759 optimizer-init events to node-local cgroup samples.

Reads the two sanitized evidence tarballs and prints only numeric aggregates;
does not extract files or print process IDs, paths, command lines, or samples.
The cgroup `file` counter includes `shmem`; never sum those two fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


GIB = 1 << 30
FIELDS = ('anon', 'file', 'shmem', 'active_file', 'inactive_file', 'unevictable')


def _digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 << 20), b''):
            sha.update(part)
    return sha.hexdigest()


def analyze(path):
    events, samples = [], []
    with tarfile.open(path, 'r:gz') as archive:
        memories = [item for item in archive.getmembers() if item.name.endswith('/memory.jsonl')]
        event_files = [item for item in archive.getmembers()
                       if '/cpu_optimizer_events/rank_' in item.name and item.name.endswith('.jsonl')]
        if len(memories) != 1 or len(event_files) != 8:
            raise ValueError('expected one memory stream and eight optimizer event streams')
        for line in archive.extractfile(memories[0]):
            if line.strip():
                samples.append(json.loads(line))
        for item in event_files:
            for line in archive.extractfile(item):
                row = json.loads(line)
                if row.get('phase') in ('initialize_start', 'initialize_complete', 'bucket_updates_start'):
                    events.append(row)
    if not samples:
        raise ValueError('empty memory stream')
    samples.sort(key=lambda row: row['wall_time_ns'])
    starts = [row['wall_time_ns'] for row in events if row['phase'] == 'initialize_start']
    finishes = [row for row in events if row['phase'] == 'initialize_complete']
    updates = [row for row in events if row['phase'] == 'bucket_updates_start']
    if len(starts) != 8:
        raise ValueError('missing or repeated optimizer initialization start')
    start_time = min(starts)
    first = min(samples, key=lambda row: abs(row['wall_time_ns'] - start_time))
    last = samples[-1]

    def summarize(row):
        stat = row['cgroup_memory_stat']
        return {'current_gib': row['cgroup_memory_current_bytes'] / GIB,
                **{key + '_gib': stat[key] / GIB for key in FIELDS}}

    a, b = summarize(first), summarize(last)
    return {'archive_sha256': _digest(path), 'initialize_start_events': len(starts),
            'initialize_complete_events': len(finishes), 'bucket_update_start_events': len(updates),
            'start_sample_distance_seconds': abs(first['wall_time_ns'] - start_time) / 1e9,
            'at_first_init': a, 'last_sample': b,
            'last_minus_first_gib': {key: b[key] - a[key] for key in a},
            'limits': 'node-local samples; correlation is not attribution; file includes shmem'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('node0', type=Path)
    parser.add_argument('node1', type=Path)
    args = parser.parse_args()
    print(json.dumps({'node0': analyze(args.node0), 'node1': analyze(args.node1)}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
