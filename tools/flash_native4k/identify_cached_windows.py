#!/usr/bin/env python3
"""Match explicit memory-mapped metadata files to archived real rank0 windows.

Never enumerate dataset directories. The caller supplies cache paths obtained
from the loader process mappings; hash-check each candidate's window identity.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--cache', type=Path, nargs=3, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    samples = {}
    with args.trace.open() as stream:
        for line in stream:
            row = json.loads(line)
            for sample in row['samples']:
                samples.setdefault(sample['source'], sample)
            if set(samples) == {27, 30, 52}:
                break
    if set(samples) != {27, 30, 52}:
        raise ValueError('trace does not identify all 3 fixed sources')
    manifest = '5f1c2e97378ada897857c29f632bb1f866f1814472e36c95fba223750a73690b'
    results = {}
    for path in args.cache:
        with pa.memory_map(str(path), 'r') as mapping:
            reader = pa.ipc.open_file(mapping)
            for source, sample in samples.items():
                index, epoch = sample['index'], sample['epoch']
                lo, hi = 0, reader.num_record_batches
                while lo < hi:
                    mid = (lo + hi) // 2
                    b = reader.get_batch(mid)
                    ends = b.column(b.schema.get_field_index('__window_ends'))
                    if ends[-1].as_py() <= index:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo == reader.num_record_batches:
                    continue
                batch = reader.get_batch(lo)
                ends = batch.column(batch.schema.get_field_index('__window_ends'))
                left, right = 0, len(ends)
                while left < right:
                    mid = (left + right) // 2
                    if ends[mid].as_py() <= index:
                        left = mid + 1
                    else:
                        right = mid
                end = ends[left].as_py()
                count = batch.column(batch.schema.get_field_index('__window_counts'))[left].as_py()
                episode = batch.column(batch.schema.get_field_index('episode_index'))[left].as_py()
                window = index - (end - count)
                payload = [manifest, source, episode, window, epoch]
                key = hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()
                if key == sample['key']:
                    if source in results:
                        raise ValueError(f'ambiguous metadata mapping for source {source}')
                    row = batch.slice(left, 1).to_pylist()[0]
                    results[source] = {'cache': str(path), 'batch': lo, 'row': left, 'window_index': window,
                                       'episode_index': episode, 'index': index, 'epoch': epoch,
                                       'key': key, 'data_path': row['data_path']}
    if set(results) != {27, 30, 52}:
        raise ValueError('could not unambiguously match all three windows')
    with args.output.open('x') as out:
        json.dump(results, out, indent=2, sort_keys=True)
        out.write('\n')


if __name__ == '__main__':
    main()
