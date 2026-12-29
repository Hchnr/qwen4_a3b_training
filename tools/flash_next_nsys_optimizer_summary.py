#!/usr/bin/env python3
"""Summarize one-rank optimizer NVTX host ranges and linked CUDA memcpy.

This reads a local Nsight SQLite export. CUDA runtime-to-memcpy correlation is
reported only when its correlation ID is unique in both tables. It is an
exploratory partial linkage, not whole-step time, throughput or MFU.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median
from urllib.parse import quote

from flash_next_nsys_sqlite_summary import duration, union


def summary(path):
    if not path.is_file():
        raise ValueError('missing SQLite file')
    c = sqlite3.connect('file:' + quote(str(path.resolve())) + '?mode=ro', uri=True)
    c.row_factory = sqlite3.Row
    try:
        cols = {r['name'] for r in c.execute('pragma table_info(NVTX_EVENTS)')}
        if not {'start','end','globalTid'} <= cols or not ({'text','textId'} & cols):
            raise ValueError('NVTX ranges missing required columns')
        string_cols = {r['name'] for r in c.execute('pragma table_info(StringIds)')}
        strings = dict(c.execute('select id,value from StringIds')) if {'id','value'} <= string_cols else {}
        names = [x for x in ('text','textId') if x in cols]
        rows = c.execute('select start,end,globalTid,'+','.join(names)+' from NVTX_EVENTS')
        by_phase = defaultdict(list)
        ranges = defaultdict(list)
        for r in rows:
            label = r['text'] if 'text' in cols else None
            if not label and 'textId' in cols:
                label = strings.get(r['textId'])
            if not isinstance(label,str) or not label.startswith('flash.adamw.'):
                continue
            start,end,tid = r['start'],r['end'],r['globalTid']
            if not all(type(v) is int for v in (start,end,tid)) or start >= end:
                raise ValueError('incomplete or invalid optimizer NVTX range')
            phase = label.split(' ',1)[0].removeprefix('flash.adamw.')
            by_phase[phase].append(end-start)
            ranges[tid].append((start,end,phase))
        if not by_phase:
            raise ValueError('no optimizer NVTX ranges; check rank and capture window')
        for values in ranges.values():
            values.sort()
            if any(a[1] > b[0] for a,b in zip(values,values[1:])):
                raise ValueError('overlapping optimizer ranges on the same host thread')
        starts = {tid:[value[0] for value in values] for tid,values in ranges.items()}
        runtime_cols={r['name'] for r in c.execute('pragma table_info(CUPTI_ACTIVITY_KIND_RUNTIME)')}
        copy_cols={r['name'] for r in c.execute('pragma table_info(CUPTI_ACTIVITY_KIND_MEMCPY)')}
        supported={'start','globalTid','correlationId'}<=runtime_cols and {'start','end','correlationId','copyKind','bytes'}<=copy_cols
        links=defaultdict(lambda:{'intervals':[],'bytes':Counter(),'events':Counter()})
        stats={'runtime_events_inside_nvtx':0,'unique_memcpy_links':0,'ambiguous_correlation_ids':0,
               'unlinked_memcpy_events':0}
        if supported:
            runtime_counts=Counter(); scoped={}
            for r in c.execute('select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
                corr,start,tid=r['correlationId'],r['start'],r['globalTid']
                if type(corr) is not int or corr <= 0:
                    continue
                runtime_counts[corr]+=1
                if tid not in starts or type(start) is not int:
                    continue
                index = bisect_right(starts[tid],start)-1
                if index >= 0:
                    begin,end,phase = ranges[tid][index]
                    if start < end:
                        stats['runtime_events_inside_nvtx']+=1
                        scoped[corr]=phase
            memcpy_counts=Counter()
            for r in c.execute('select correlationId from CUPTI_ACTIVITY_KIND_MEMCPY'):
                if type(r['correlationId']) is int:
                    memcpy_counts[r['correlationId']]+=1
            for r in c.execute('select start,end,correlationId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY'):
                corr=r['correlationId']
                if corr not in scoped:
                    stats['unlinked_memcpy_events']+=1
                    continue
                if runtime_counts[corr]!=1 or memcpy_counts[corr]!=1:
                    stats['ambiguous_correlation_ids']+=1
                    continue
                start,end,size=r['start'],r['end'],r['bytes']
                if not all(type(v) is int for v in (start,end,size)) or start >= end or size<0:
                    raise ValueError('invalid memcpy range or size')
                phase=scoped[corr];kind=str(r['copyKind'])
                links[phase]['intervals'].append((start,end))
                links[phase]['events'][kind]+=1;links[phase]['bytes'][kind]+=size
                stats['unique_memcpy_links']+=1
        phases={}
        for phase, values in sorted(by_phase.items()):
            link=links[phase]
            phases[phase]={'host_range_count':len(values),'host_duration_sum_ns':sum(values),
                           'host_duration_median_ns':median(values),'host_duration_max_ns':max(values),
                           'linked_gpu_memcpy_union_ns':duration(union(link['intervals'])) if supported else None,
                           'linked_memcpy_events_by_raw_kind':dict(link['events']) if supported else None,
                           'linked_memcpy_bytes_by_raw_kind':dict(link['bytes']) if supported else None}
        return {'input':str(path.resolve()),'phases':phases,'linkage_available':supported,
                'linkage_stats':stats if supported else None,
                'limitations':['Host ranges record enqueue, wait and CPU call wall time, not necessarily completed GPU work.',
                    'Only globally unique runtime/memcpy correlation IDs are linked; unmatched or ambiguous copies are omitted.',
                    'GPU memcpy kind values are raw Nsight IDs; dtype conversions may include separate kernels.',
                    'Overlapping host ranges and device transfers must not be summed into a critical path.',
                    'Single rank and a short profiled window do not establish WORLD behavior, MFU, or unprofiled throughput.']}
    finally:
        c.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sqlite',type=Path)
    print(json.dumps(summary(p.parse_args().sqlite),indent=2))


if __name__=='__main__':main()
