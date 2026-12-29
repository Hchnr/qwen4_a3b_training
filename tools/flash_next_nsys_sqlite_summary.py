#!/usr/bin/env python3
"""Summarize CUDA kernel intervals in an Nsight Systems SQLite export.

Intervals are unions per device, not sums of kernel durations across streams.
Names alone cannot reliably identify all pointwise or communication operations.
This is exploratory profiler data, not an MFU calculator.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote


COMM = re.compile(r'nccl|rccl', re.IGNORECASE)
POINTWISE = re.compile(r'elementwise|pointwise|triton_poi_fused', re.IGNORECASE)
MATMUL = re.compile(r'gemm|matmul|cublas|cutlass', re.IGNORECASE)


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if start >= end:
            raise ValueError('kernel interval is empty or reversed')
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def duration(intervals):
    return sum(end - start for start, end in intervals)


def intersection(a, b):
    result, i, j = 0, 0, 0
    while i < len(a) and j < len(b):
        result += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return result


def read_sqlite(path, *, start=None, end=None, top=20):
    if (start is None) != (end is None) or (start is not None and not 0 <= start < end):
        raise ValueError('provide both valid from/to timestamps in Nsight ns, or neither')
    if top < 1 or not path.is_file():
        raise ValueError('invalid top count or missing SQLite file')
    connection = sqlite3.connect('file:' + quote(str(path.resolve())) + '?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        columns = {r['name'] for r in connection.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)')}
        if not {'start', 'end', 'deviceId'} <= columns or not ({'demangledName', 'shortName'} & columns):
            raise ValueError('Nsight CUDA kernel table missing required columns')
        ids_columns = {r['name'] for r in connection.execute('PRAGMA table_info(StringIds)')}
        if not {'id', 'value'} <= ids_columns:
            raise ValueError('Nsight StringIds table missing required columns')
        strings = dict(connection.execute('SELECT id, value FROM StringIds'))
        names = [x for x in ('demangledName', 'shortName') if x in columns]
        fields = ['start', 'end', 'deviceId', *names] + (['globalPid'] if 'globalPid' in columns else [])
        statement = 'SELECT ' + ','.join(fields) + ' FROM CUPTI_ACTIVITY_KIND_KERNEL'
        parameters = ()
        if start is not None:
            statement += ' WHERE end > ? AND start < ?'
            parameters = (start, end)
        devices = defaultdict(lambda: {'all': [], 'comm': [], 'noncomm': [], 'pointwise': [], 'matmul': [],
                                        'pids': set(), 'names': Counter(), 'counts': Counter()})
        for row in connection.execute(statement, parameters):
            a, b, device = row['start'], row['end'], row['deviceId']
            if type(a) is not int or type(b) is not int or type(device) is not int or a >= b:
                raise ValueError('invalid kernel interval or device')
            if start is not None:
                a, b = max(a, start), min(b, end)
            name = next((strings[row[key]] for key in names if row[key] in strings), '<unknown>')
            group = devices[device]
            if 'globalPid' in columns and row['globalPid'] is not None:
                group['pids'].add(row['globalPid'])
            group['all'].append((a, b))
            group['comm' if COMM.search(name) else 'noncomm'].append((a, b))
            if POINTWISE.search(name):
                group['pointwise'].append((a, b))
            if MATMUL.search(name):
                group['matmul'].append((a, b))
            group['names'][name] += b - a
            group['counts'][name] += 1
        if not devices:
            raise ValueError('no CUDA kernel activity in requested window')
        copy_columns = {r['name'] for r in connection.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)')}
        copy_available = {'start', 'end', 'deviceId'} <= copy_columns
        copies = defaultdict(lambda: {'intervals': [], 'kinds': Counter(), 'whole_bytes': Counter(),
                                      'clipped_count': 0})
        if copy_available:
            copy_fields = ['start', 'end', 'deviceId']
            copy_fields += [name for name in ('copyKind', 'bytes') if name in copy_columns]
            query = 'SELECT ' + ','.join('"' + name + '"' for name in copy_fields) + ' FROM CUPTI_ACTIVITY_KIND_MEMCPY'
            params = ()
            if start is not None:
                query += ' WHERE end > ? AND start < ?'
                params = (start, end)
            for row in connection.execute(query, params):
                a, b, device = row['start'], row['end'], row['deviceId']
                if type(a) is not int or type(b) is not int or a >= b or type(device) is not int:
                    raise ValueError('invalid CUDA memcpy interval or device')
                clipped = start is not None and (a < start or b > end)
                if start is not None:
                    a, b = max(a, start), min(b, end)
                copy = copies[device]
                copy['intervals'].append((a, b))
                copy['clipped_count'] += int(clipped)
                kind = str(row['copyKind']) if 'copyKind' in copy_columns else 'unreported'
                copy['kinds'][kind] += 1
                if not clipped and 'bytes' in copy_columns:
                    size = row['bytes']
                    if type(size) is not int or size < 0:
                        raise ValueError('invalid CUDA memcpy byte count')
                    copy['whole_bytes'][kind] += size
        result = []
        for device, group in sorted(devices.items()):
            all_gpu, comm, noncomm, pointwise, matmul = (union(group[k]) for k in ('all', 'comm', 'noncomm', 'pointwise', 'matmul'))
            overlap = intersection(comm, noncomm)
            copy = copies.get(device, {'intervals': [], 'kinds': Counter(), 'whole_bytes': Counter(), 'clipped_count': 0})
            copy_intervals = union(copy['intervals'])
            result.append({'device_id': device, 'global_pids': sorted(group['pids']),
                           'interval_first_ns': all_gpu[0][0], 'interval_last_ns': all_gpu[-1][1],
                           'kernel_active_union_ns': duration(all_gpu), 'name_matched_comm_union_ns': duration(comm),
                           'other_kernel_union_ns': duration(noncomm), 'comm_other_overlap_ns': overlap,
                           'comm_overlap_fraction': overlap / duration(comm) if comm else None,
                           'name_matched_elementwise_union_ns': duration(pointwise),
                           'name_matched_matmul_union_ns': duration(matmul),
                           'comm_matmul_overlap_ns': intersection(comm, matmul),
                           'memcpy': {'available': copy_available,
                                      'union_ns': duration(copy_intervals) if copy_available else None,
                                      'overlap_with_kernel_union_ns': intersection(copy_intervals, all_gpu) if copy_available else None,
                                      'events_by_raw_kind': dict(copy['kinds']) if copy_available else None,
                                      'whole_event_bytes_by_raw_kind': dict(copy['whole_bytes']) if copy_available and 'bytes' in copy_columns else None,
                                      'boundary_clipped_events': copy['clipped_count'] if copy_available else None},
                           'top_names_by_summed_kernel_duration_ns': [
                               {'name': name, 'duration_ns': value, 'launches': group['counts'][name]}
                               for name, value in group['names'].most_common(top)]})
        return {'input': str(path.resolve()), 'requested_window_ns': [start, end], 'devices': result,
                'memcpy_only_devices': sorted(set(copies) - set(devices)) if copy_available else None,
                'limitations': ['NCCL/RCCL, elementwise and matmul are name matches, not exhaustive semantic labels.',
                    'Other-kernel time includes synchronization and kernels not recognized as communication.',
                    'Intervals are unioned on each device; name totals may double count concurrent kernels.',
                    'NCCL kernels may wait for peers; overlap is simultaneous device activity, not proof of useful hidden latency.',
                    'Memcpy kinds are raw IDs; byte totals exclude boundary-clipped events.',
                    'CPU work, untraced processes and GPU utilization outside capture are excluded.',
                    'Nsight capture, context tracing and buffering may perturb performance; compare against an unprofiled run.',
                    'Do not compare timestamps across independent node captures without clock alignment.']}
    finally:
        connection.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite', type=Path)
    p.add_argument('--from-ns', type=int, dest='start')
    p.add_argument('--to-ns', type=int, dest='end')
    p.add_argument('--top', type=int, default=20)
    args = p.parse_args()
    print(json.dumps(read_sqlite(args.sqlite, start=args.start, end=args.end, top=args.top), indent=2))


if __name__ == '__main__':
    main()
