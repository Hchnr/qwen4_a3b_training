"""Summarize one rank-zero Nsight SQLite capture without process identities."""
import argparse
import collections
import json
import sqlite3


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def duration(intervals):
    return sum(end - start for start, end in intervals)


def intersection(left, right):
    left, right = merge(left), merge(right)
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        start, end = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if end > start:
            result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def name_tags(name):
    value = name.lower()
    tags = []
    if 'nvjet' in value or 'gemm' in value:
        tags.append('gemm_name_or_nvjet')
    if any(x in value for x in ('attention', 'attn', 'flash_fwd', 'flash_bwd', 'fmha', 'qsa')):
        tags.append('attention_qsa_name')
    if any(x in value for x in ('moe', 'permute', 'sort_chunks_by_map', 'row_id_map', 'chunk_sort_map')):
        tags.append('moe_or_reordering_name')
    return tags


def summarize(path, device):
    c = sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True)
    try:
        windows = list(c.execute("select e.start,e.end from NVTX_EVENTS e left join StringIds s "
                                 "on s.id=e.textId where coalesce(e.text,s.value)='flash.train_step' "
                                 "and e.end is not null"))
        if len(windows) != 1 or windows[0][1] <= windows[0][0]:
            raise ValueError('expected exactly one complete train-step NVTX window')
        start, end = windows[0]
        groups = {'nccl': [], 'non_nccl': []}
        comm_kernels = []
        top = collections.defaultdict(lambda: [0, 0])
        name_groups = collections.defaultdict(lambda: [0, 0])
        devices = set()
        for a, b, dev, name in c.execute(
                'select k.start,k.end,k.deviceId,coalesce(s.value,\'<unknown>\') '
                'from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on s.id=k.demangledName '
                'where k.start < ? and k.end > ?', (end, start)):
            devices.add(dev)
            if dev != device:
                continue
            a, b = max(a, start), min(b, end)
            group = 'nccl' if 'nccl' in name.lower() else 'non_nccl'
            groups[group].append((a, b))
            if group == 'nccl':
                comm_kernels.append((a, b, name))
            top[name][0] += 1
            top[name][1] += b - a
            for tag in name_tags(name):
                name_groups[tag][0] += 1
                name_groups[tag][1] += b - a
        if devices != {device} or not any(groups.values()):
            raise ValueError('expected GPU kernels only on requested device')
        nccl, other = map(merge, (groups['nccl'], groups['non_nccl']))
        busy = merge(nccl + other)
        sync, sync_names = [], collections.defaultdict(lambda: [0, 0])
        for a, b, name in c.execute(
                "select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r "
                "join StringIds s on s.id=r.nameId where r.start < ? and r.end > ? "
                "and lower(s.value) like '%synchronize%'", (end, start)):
            a, b = max(a, start), min(b, end)
            sync.append((a, b))
            sync_names[name][0] += 1
            sync_names[name][1] += b - a
        host_sync = merge(sync)
        seconds = lambda n: n / 1e9
        runtime_apis = [{'name': name, 'calls': calls, 'duration_sum_seconds': seconds(total)}
                        for name, calls, total in c.execute(
                            'select s.value,count(*),sum(min(r.end,?)-max(r.start,?)) '
                            'from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId '
                            'where r.start < ? and r.end > ? group by s.value '
                            'order by sum(min(r.end,?)-max(r.start,?)) desc limit 25',
                            (end, start, end, start, end, start))]
        phases = {}
        phase_ranges = {}
        for name in ('flash.forward', 'flash.backward', 'flash.optimizer_mixed_precision',
                     'flash.cpu_adam_bucket', 'flash.qsa_core_and_kl'):
            ranges = [(max(a, start), min(b, end)) for a, b in c.execute(
                "select e.start,e.end from NVTX_EVENTS e left join StringIds s on s.id=e.textId "
                "where coalesce(e.text,s.value)=? and e.end is not null "
                "and e.start < ? and e.end > ?", (name, end, start))]
            phase = merge(ranges)
            phase_ranges[name] = phase
            phases[name] = {'ranges': len(ranges), 'host_range_union_seconds': seconds(duration(phase)),
                            'gpu_kernel_overlap_seconds': seconds(duration(intersection(phase, busy))),
                            'gpu_nccl_kernel_overlap_seconds': seconds(duration(intersection(phase, nccl)))}
        copies = list(c.execute('select m.start,m.end,m.bytes,coalesce(e.label,\'<unknown>\') '
                                'from CUPTI_ACTIVITY_KIND_MEMCPY m left join ENUM_CUDA_MEMCPY_OPER e '
                                'on e.id=m.copyKind where m.deviceId=? and m.start < ? and m.end > ?',
                                (device, end, start)))
        phase_copies = {}
        for name in ('flash.optimizer_mixed_precision', 'flash.cpu_adam_bucket'):
            phase = phase_ranges[name]
            by_kind = {}
            for a, b, count, kind in copies:
                clipped = intersection([(a, b)], phase)
                if not clipped:
                    continue
                result = by_kind.setdefault(kind, {'events_overlapping': 0, 'fully_contained_bytes': 0,
                                                   'intervals': []})
                result['events_overlapping'] += 1
                if duration(clipped) == b - a:
                    result['fully_contained_bytes'] += count
                result['intervals'].extend(clipped)
            for item in by_kind.values():
                intervals = merge(item.pop('intervals'))
                item['gpu_copy_union_seconds'] = seconds(duration(intervals))
                item['gpu_copy_kernel_overlap_seconds'] = seconds(duration(intersection(intervals, busy)))
            phase_copies[name] = by_kind
        phase_comm = {}
        for name in ('flash.forward', 'flash.backward', 'flash.optimizer_mixed_precision',
                     'flash.cpu_adam_bucket'):
            by_kind = {}
            for a, b, kernel_name in comm_kernels:
                clipped = intersection([(a, b)], phase_ranges[name])
                if not clipped:
                    continue
                low = kernel_name.lower()
                kind = ('allgather' if 'allgather' in low else
                        'reducescatter' if 'reducescatter' in low else
                        'sendrecv' if 'sendrecv' in low else 'other_nccl')
                item = by_kind.setdefault(kind, {'events_overlapping': 0, 'overlap_sum_ns': 0,
                                                  'intervals': []})
                item['events_overlapping'] += 1
                item['overlap_sum_ns'] += duration(clipped)
                item['intervals'].extend(clipped)
            for item in by_kind.values():
                item['overlap_sum_seconds'] = seconds(item.pop('overlap_sum_ns'))
                item['overlap_union_seconds'] = seconds(duration(merge(item.pop('intervals'))))
            phase_comm[name] = by_kind
        return {'scope': 'one device, one captured NVTX window; events may overlap and capture perturbs execution',
                'device': device, 'window_seconds': seconds(end - start),
                'kernel_busy_union_seconds': seconds(duration(busy)),
                'nccl_kernel_union_seconds': seconds(duration(nccl)),
                'non_nccl_kernel_union_seconds': seconds(duration(other)),
                'nccl_non_nccl_overlap_seconds': seconds(duration(intersection(nccl, other))),
                'kernel_launches': sum(len(v) for v in groups.values()),
                'nccl_kernel_launches': len(groups['nccl']),
                'cuda_sync_api_host_union_seconds': seconds(duration(host_sync)),
                'cuda_sync_api_and_gpu_kernel_overlap_seconds': seconds(duration(intersection(host_sync, busy))),
                'host_phase_gpu_overlap': phases,
                'host_phase_gpu_memcpy_overlap': phase_copies,
                'host_phase_nccl_overlap': phase_comm,
                'name_groups': {k: {'calls': v[0], 'duration_sum_seconds': seconds(v[1])}
                                for k, v in sorted(name_groups.items())},
                'cuda_sync_apis': [{'name': k, 'calls': v[0], 'duration_sum_seconds': seconds(v[1])}
                                   for k, v in sorted(sync_names.items(), key=lambda x: -x[1][1])],
                'cuda_runtime_apis_top': runtime_apis,
                'top_kernels': [{'name': k, 'calls': v[0], 'duration_sum_seconds': seconds(v[1])}
                                for k, v in sorted(top.items(), key=lambda x: -x[1][1])[:20]],
                'warning': 'Summed kernel/API durations may overlap; NCCL identified from kernel name only. '
                           'Host API overlap is temporal, not causal; not a 16-GPU measurement.'}
    finally:
        c.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite')
    p.add_argument('--device', type=int, default=0)
    args = p.parse_args()
    print(json.dumps(summarize(args.sqlite, args.device), indent=2))


if __name__ == '__main__':
    main()
