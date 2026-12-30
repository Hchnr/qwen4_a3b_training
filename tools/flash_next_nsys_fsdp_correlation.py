"""Correlate NCCL GPU kernels to CUDA runtime launches and host NVTX scopes."""
import argparse
import bisect
import collections
import json
import sqlite3

from flash_next_nsys_summary import merge


def summarize(path):
    c = sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True)
    try:
        windows = list(c.execute("select e.start,e.end from NVTX_EVENTS e left join StringIds s "
                                 "on s.id=e.textId where coalesce(e.text,s.value)='flash.train_step' "
                                 "and e.end is not null"))
        if len(windows) != 1 or windows[0][1] <= windows[0][0]:
            raise ValueError('expected exactly one complete train-step NVTX window')
        window_start, window_end = windows[0]
        names = ('flash.fsdp_unshard_dispatch', 'flash.fsdp_inner_reduce_dispatch',
                 'flash.fsdp_outer_reduce_dispatch', 'flash.forward', 'flash.backward',
                 'flash.optimizer_mixed_precision')
        stages = {}
        for name in names:
            tids = collections.defaultdict(list)
            for tid, start, end in c.execute(
                    'select e.globalTid,e.start,e.end from NVTX_EVENTS e left join StringIds s '
                    'on s.id=e.textId where coalesce(e.text,s.value)=? and e.end is not null', (name,)):
                tids[tid].append((start, end))
            stages[name] = {tid: merge(ranges) for tid, ranges in tids.items()}
        global_phases = {name: merge([interval for ranges in stages[name].values() for interval in ranges])
                         for name in ('flash.forward', 'flash.backward', 'flash.optimizer_mixed_precision')}
        fsdp_by_phase = collections.defaultdict(lambda: collections.defaultdict(int))
        module_scopes = collections.defaultdict(list)
        for tid, start, end, name in c.execute(
                "select e.globalTid,e.start,e.end,coalesce(e.text,s.value) from NVTX_EVENTS e "
                "left join StringIds s on s.id=e.textId where e.end is not null "
                "and coalesce(e.text,s.value) like 'MFSDP % unshard'"):
            module_scopes[tid].append((start, end, name))
        module_allgather = collections.defaultdict(lambda: {'kernels': 0, 'duration_sum_seconds': 0.0})
        per_kind = collections.defaultdict(lambda: {'kernels': 0, 'seconds': 0.0,
                                                     'matched_scopes': collections.defaultdict(int)})
        seen = set()
        query = ('select k.correlationId,k.start,k.end,r.globalTid,r.start,r.end,s.value '
                 'from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName '
                 'join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId=k.correlationId '
                 "where k.deviceId=0 and lower(s.value) like '%nccl%' and k.start < ? and k.end > ?")
        for corr, ka, kb, tid, ra, rb, name in c.execute(query, (window_end, window_start)):
            if corr in seen:
                raise ValueError('ambiguous reused CUDA runtime correlation ID')
            seen.add(corr)
            low = name.lower()
            kind = ('allgather' if 'allgather' in low else
                    'reducescatter' if 'reducescatter' in low else
                    'sendrecv' if 'sendrecv' in low else 'other_nccl')
            item = per_kind[kind]
            item['kernels'] += 1
            item['seconds'] += (min(kb, window_end) - max(ka, window_start)) / 1e9
            if kind == 'allgather':
                matches = sorted((b - a, name) for a, b, name in module_scopes.get(tid, [])
                                 if a <= ra and rb <= b)
                if not matches:
                    category = 'no_module_scope'
                else:
                    narrowest = [name for span, name in matches if span == matches[0][0]]
                    labels = {'expert_parameter_unshard' if '.mlp.experts ' in name
                              else 'other_parameter_unshard' for name in narrowest}
                    category = next(iter(labels)) if len(labels) == 1 else 'ambiguous'
                module_allgather[category]['kernels'] += 1
                module_allgather[category]['duration_sum_seconds'] += (
                    min(kb, window_end) - max(ka, window_start)) / 1e9
            matched = set()
            for stage, tids in stages.items():
                ranges = tids.get(tid, [])
                pos = bisect.bisect_right(ranges, (ra, float('inf'))) - 1
                if pos >= 0 and ranges[pos][0] <= ra and rb <= ranges[pos][1]:
                    item['matched_scopes'][stage] += 1
                    matched.add(stage)
            for stage in ('flash.fsdp_unshard_dispatch', 'flash.fsdp_inner_reduce_dispatch'):
                if stage in matched:
                    for phase, ranges in global_phases.items():
                        pos = bisect.bisect_right(ranges, (ra, float('inf'))) - 1
                        if pos >= 0 and ranges[pos][0] <= ra and rb <= ranges[pos][1]:
                            fsdp_by_phase[stage + ':' + kind][phase] += 1
        nccl_count = c.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k "
                               "join StringIds s on s.id=k.demangledName "
                               "where k.deviceId=0 and lower(s.value) like '%nccl%' and k.start < ? and k.end > ?",
                               (window_end, window_start)).fetchone()[0]
        return {'nccl_kernels': nccl_count, 'uniquely_correlated_runtime_launches': len(seen),
                'kinds': per_kind, 'fsdp_launches_with_global_phase_overlap': fsdp_by_phase,
                'allgather_by_narrowest_unshard_module_scope': module_allgather,
                'scope': 'rank0 device0 only; runtime launch must be fully contained in the same-thread host NVTX scope',
                'warning': 'Scopes nest; global phase association uses time only, and runtime launch association '
                           'does not establish distributed group or necessity. Unmatched kernels may launch outside '
                           'these host scopes.'}
    finally:
        c.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite')
    args = p.parse_args()
    print(json.dumps(summarize(args.sqlite), indent=2))


if __name__ == '__main__':
    main()
