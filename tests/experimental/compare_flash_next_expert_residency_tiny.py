"""Strict digest comparison for one two-GPU synthetic residency A/B or A/A."""
import argparse
from collections import Counter
import json
from pathlib import Path


def validate_lifecycle(rows,mode):
    if not isinstance(rows,list) or not rows:raise ValueError('lifecycle trace missing')
    labels={r.get('label') for r in rows if isinstance(r,dict)}
    if not {'unshard_enter','unshard_exit','reshard_enter','reshard_exit','forward_pre','backward_pre'}<=labels:
        raise ValueError('lifecycle stages missing')
    for row in rows:
        if (not isinstance(row,dict) or row.get('event_complete_after_sync') is not True
                or type(row.get('stream')) is not int or type(row.get('allgather_stream')) is not int):
            raise ValueError('CUDA lifecycle event incomplete')
        if row['label'] in ('unshard_exit','forward_pre'):
            if (row.get('full_binding') is not True or row.get('storage_allocated') is not True
                    or row.get('unshard_events')!=['BACKWARD','FORWARD']):
                raise ValueError('unshard lifecycle binding/event mismatch')
        if row['label']=='reshard_exit':
            if row.get('shard_binding') is not True:raise ValueError('reshard did not rebind shard')
            if mode=='observe' and (row.get('storage_allocated') is not False or row.get('unshard_events')!=[]):
                raise ValueError('observe reshard did not release storage')
    if not any(r.get('label')=='reshard_exit' and r.get('storage_allocated') is False
               and r.get('unshard_events')==[] for r in rows):
        raise ValueError('no final clean reshard observed')


def compare(reference,candidate,*,same_mode=False):
    comparisons=[]
    for rank in range(2):
        a=json.loads((Path(reference)/f'expert-retention-rank-{rank}.json').read_text())
        b=json.loads((Path(candidate)/f'expert-retention-rank-{rank}.json').read_text())
        expected=('observe','observe' if same_mode else 'hold')
        if (a.get('rank')!=rank or b.get('rank')!=rank or (a.get('mode'),b.get('mode'))!=expected
                or a.get('prefetch') not in ('zero','recorded') or a.get('prefetch')!=b.get('prefetch')):
            raise ValueError('mode, rank or prefetch identity mismatch')
        if a.get('input_identity')!=b.get('input_identity') or len(a.get('input_identity',[]))!=4:
            raise ValueError('microbatch input identity mismatch')
        if (not a.get('frozen_before') or a.get('frozen_before')!=a.get('frozen_after')
                or a.get('frozen_before')!=b.get('frozen_before') or b.get('frozen_before')!=b.get('frozen_after')):
            raise ValueError('frozen Engram digest mismatch')
        if a.get('router_hash')!=b.get('router_hash'):
            raise ValueError('router digest mismatch')
        counts=Counter(item['layer'] for item in a.get('router_hash',[]))
        required={*(f'trunk.{i}' for i in range(48)),'mtp.0'}
        if set(counts)!=required or any(v<8 for v in counts.values()):
            raise ValueError('router coverage missing')
        if len(a.get('history',[]))!=2 or len(b.get('history',[]))!=2:
            raise ValueError('two complete updates required')
        for step,(x,y) in enumerate(zip(a['history'],b['history'],strict=True),1):
            validate_lifecycle(x.get('lifecycle_trace'),a['mode'])
            validate_lifecycle(y.get('lifecycle_trace'),b['mode'])
            if len(x.get('losses',[]))!=4 or len(x.get('component_digests',[]))!=4:
                raise ValueError('four microbatches required')
            if any(len(c)!=15 for c in x['component_digests']):raise ValueError('CE/MTP/13 QSA output missing')
            for field in ('losses','component_digests','grads','weights','optimizer'):
                if x.get(field)!=y.get(field):raise ValueError(f'rank {rank} step {step} {field} differs')
            if not x.get('grads') or not any(v is not None for v in x['grads'].values()):
                raise ValueError('gradients missing')
            if x.get('selected_reduces')!=y.get('selected_reduces') or x['selected_reduces']<4:
                raise ValueError('gradient reduction count mismatch')
            ag,bg=x.get('selected_gathers'),y.get('selected_gathers')
            if not isinstance(ag,int) or not isinstance(bg,int) or min(ag,bg)<1:
                raise ValueError('gather counters missing')
            if (same_mode and ag!=bg) or (not same_mode and bg>=ag):
                raise ValueError('selected gather counter condition failed')
            comparisons.append({'rank':rank,'step':step,'reference_gathers':ag,'candidate_gathers':bg,
                                'reductions':x['selected_reduces'],'gradient_tensors':len(x['grads'])})
    return {'result':'EXACT_DIGEST_MATCH','same_mode':same_mode,'comparisons':comparisons,
            'scope':'synthetic WORLD2 EP1/DP2 GA4; not production, EP8/EDP2 or performance'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--same-mode',action='store_true')
    a=p.parse_args();result=compare(a.reference,a.candidate,same_mode=a.same_mode)
    with a.output.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
