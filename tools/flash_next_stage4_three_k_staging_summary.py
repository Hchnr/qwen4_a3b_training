"""Compare safe 2K/3K staging costs, not MFU or source-identity evidence."""
import json
import math
from pathlib import Path
import sys

_KEYS=frozenset({'iteration','rank','fetch_calls','cache_present_before_fetch','cache_absent_before_fetch',
    'cache_unknown_before_fetch','fetch_verify_ns','tensor_hash_ns','collate_verify_ns','staging_total_ns',
    'process_read_bytes_delta','physical_sequence_length','microbatches','cache_semantics','io_semantics'})
_TIMES=('fetch_verify_ns','tensor_hash_ns','collate_verify_ns','staging_total_ns')
_NUMERIC=_KEYS-{'cache_semantics','io_semantics'}


def _rows(rows,*,world_size,steps,physical,ga):
    if type(rows) not in (list,tuple):raise ValueError('invalid staging rows')
    result={}
    for row in rows:
        if (type(row) is not dict or set(row)!=_KEYS or any(type(row[k]) is not int or row[k]<0 for k in _NUMERIC)
                or row['physical_sequence_length']!=physical or row['microbatches']!=ga
                or not 0<=row['rank']<world_size or not 1<=row['iteration']<=steps or row['fetch_calls']<1
                or row['cache_present_before_fetch']+row['cache_absent_before_fetch']+row['cache_unknown_before_fetch']!=row['fetch_calls']
                or row['staging_total_ns']<sum(row[k] for k in _TIMES[:-1])
                or row['cache_semantics']!='membership immediately before fetch; not a provider hit counter'
                or row['io_semantics']!='process-wide /proc/self/io read_bytes delta during staging'):
            raise ValueError('invalid staging rows')
        key=(row['rank'],row['iteration'])
        if key in result:raise ValueError('duplicate staging row')
        result[key]=row
    if set(result)!={(rank,step) for rank in range(world_size) for step in range(1,steps+1)}:
        raise ValueError('incomplete staging rows')
    return result


def _p95(values):return sorted(values)[math.ceil(.95*len(values))-1]


def compare_staging(aprime,b,*,world_size=16,steps=60):
    if type(world_size) is not int or world_size<1 or type(steps) is not int or steps<1:
        raise ValueError('invalid dimensions')
    a=_rows(aprime,world_size=world_size,steps=steps,physical=2048,ga=4)
    z=_rows(b,world_size=world_size,steps=steps,physical=3072,ga=2)
    if any(a[key]['fetch_calls']!=z[key]['fetch_calls'] for key in a):raise ValueError('different verification counts')
    def summary(rows):
        result={}
        for field in _TIMES:
            values=[max(rows[(rank,step)][field] for rank in range(world_size))/1e6 for step in range(1,steps+1)]
            result[field.replace('_ns','_ms')]={'mean_world_max':sum(values)/len(values),'p95_world_max':_p95(values)}
        result['physical_read_bytes_sum']=sum(row['process_read_bytes_delta'] for row in rows.values())
        result['cache_present_before_fetch']=sum(row['cache_present_before_fetch'] for row in rows.values())
        result['cache_absent_before_fetch']=sum(row['cache_absent_before_fetch'] for row in rows.values())
        result['cache_unknown_before_fetch']=sum(row['cache_unknown_before_fetch'] for row in rows.values())
        result['fetch_calls']=sum(row['fetch_calls'] for row in rows.values())
        return result
    return {'status':'COST_ONLY_REQUIRES_PRIVATE_IDENTITY_AND_END_TO_END_AUDIT',
            'world_size':world_size,'steps':steps,'a_prime':summary(a),'b':summary(z)}


def _read(directory,world_size):
    result=[]
    for rank in range(world_size):
        path=Path(directory)/f'rank_{rank:05d}.jsonl'
        if path.stat().st_size>5<<20:raise ValueError('staging file too large')
        with path.open() as stream:
            result.extend(json.loads(line) for line in stream if line.strip())
    return result


def main():
    try:
        if len(sys.argv)!=3:raise ValueError('expected two staging directories')
        result=compare_staging(_read(sys.argv[1],16),_read(sys.argv[2],16))
    except Exception:
        print(json.dumps({'status':'INCOMPLETE'}),flush=True)
        return 1
    print(json.dumps(result,sort_keys=True),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
