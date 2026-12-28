#!/usr/bin/env python3
"""Correlate opt-in FSDP copy NVTX metadata with launched CUDA kernels.

Input is an nsys SQLite export. Candidate durations are upper bounds, not
throughput improvements; NVTX and other profiling perturb scheduling. All
unmatched/ambiguous events are explicitly counted and excluded from claims.
"""
import argparse
import bisect
from collections import Counter, defaultdict
import json
import sqlite3

PREFIX = 'qwen_fsdp_rs_copy '

def analyze(db):
    c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    rows = c.execute('''SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE COALESCE(n.text, s.value) LIKE ? ORDER BY n.start''', (PREFIX+'%',))
    ranges = []
    for start, end, tid, raw in rows:
        if end is None or tid is None:
            raise ValueError('incomplete diagnostic NVTX range')
        meta = json.loads(raw[len(PREFIX):])
        if meta.get('v') != 1:
            raise ValueError('unsupported metadata version')
        ranges.append((start, end, tid, meta))
    if not ranges:
        raise ValueError('no FSDP diagnostic markers found')
    threads = defaultdict(list)
    for i, (start, end, tid, _) in enumerate(ranges):
        threads[tid].append((start, end, i))
    starts = {t:[v[0] for v in a] for t,a in threads.items()}
    matched = defaultdict(list)
    other_kernel = Counter()
    for start,end,tid,corr,name in c.execute('''SELECT r.start,r.end,r.globalTid,r.correlationId,s.value
       FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON s.id=r.nameId
       WHERE r.globalTid IS NOT NULL ORDER BY r.start'''):
        if tid not in threads: continue
        pos=bisect.bisect_right(starts[tid],start)-1
        if pos < 0: continue
        a,b,idx = threads[tid][pos]
        if start < a or end > b: continue
        matched[corr].append(idx)
    kernels=defaultdict(list)
    ambiguous=0
    for corr,start,end,name in c.execute('''SELECT k.correlationId,k.start,k.end,s.value
       FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id=k.demangledName'''):
        indices=matched.get(corr, [])
        if len(indices)>1: ambiguous+=1
        elif len(indices)==1: kernels[indices[0]].append((start,end,name))
    groups=defaultdict(lambda: {'calls':0,'kernel_calls':0,'kernel_sum_ms':0.0,'chunk_cat_calls':0,'chunk_cat_sum_ms':0.0})
    missing=0
    for i,(_,_,_,m) in enumerate(ranges):
        key=('candidate' if m['single_tensor_layout_candidate_only'] else 'other',str(m['group_size']))
        row=groups[key];row['calls']+=1
        if not kernels[i]: missing+=1
        for start,end,name in kernels[i]:
            row['kernel_calls']+=1;row['kernel_sum_ms']+=(end-start)/1e6
            if name and 'chunk_cat_cuda_kernel' in name:
                row['chunk_cat_calls']+=1;row['chunk_cat_sum_ms']+=(end-start)/1e6
            else: other_kernel[name or '<missing-name>']+=1
    return {'markers':len(ranges),'markers_without_correlated_kernel':missing,
            'ambiguous_kernel_correlations':ambiguous,'other_kernel_names':dict(other_kernel),
            'forward_microbatch_is_inferred':True,
            'groups':{f'{k[0]}/group_size={k[1]}':v for k,v in sorted(groups.items())},
            'warning':'Kernel sums are not critical-path savings; no-zero-copy-safety conclusion.'}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('sqlite');ap.add_argument('--output');a=ap.parse_args()
    result=analyze(a.sqlite);s=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if a.output:
        with open(a.output,'x') as f:f.write(s)
    else: print(s,end='')
