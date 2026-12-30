"""Quantify synthetic residency A/A or A/B tensor differences; never a pass gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch


def digest(value):
    v=value.detach().contiguous().cpu()
    return {'shape':list(v.shape),'dtype':str(v.dtype),
            'sha256':hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def flatten(raw):
    if set(raw)!= {'grads','weights','optimizer'}:raise ValueError('bad raw state inventory')
    items={}
    for field in ('grads','weights'):
        for name,value in raw[field].items():items[(field,name)]=value
    for name,states in raw['optimizer'].items():
        if set(states)!={'master_param','exp_avg','exp_avg_sq','step'}:raise ValueError('bad Adam state inventory')
        for field,value in states.items():items[(f'optimizer.{field}',name)]=value
    return items


def expected_digest(history,key):
    section,name=key
    return history['optimizer'][name][section.split('.',1)[1]] if section.startswith('optimizer.') else history[section][name]


def analyze(reference,candidate):
    reference=Path(reference);candidate=Path(candidate);rows=[];run_info=[]
    for rank in range(2):
        a=json.loads((reference/f'expert-retention-rank-{rank}.json').read_text())
        b=json.loads((candidate/f'expert-retention-rank-{rank}.json').read_text())
        if (a.get('rank')!=rank or b.get('rank')!=rank or a.get('prefetch')!=b.get('prefetch')
                or len(a.get('history',[]))!=2 or len(b.get('history',[]))!=2
                or a.get('input_identity')!=b.get('input_identity')):
            raise ValueError('rank/prefetch/step/input identity mismatch')
        run_info.append({'rank':rank,'reference_mode':a.get('mode'),'candidate_mode':b.get('mode'),
                         'router_digest_equal':a.get('router_hash')==b.get('router_hash')})
        for step in (1,2):
            ar=flatten(torch.load(reference/f'raw-rank{rank}-step{step}.pt',map_location='cpu',weights_only=True))
            br=flatten(torch.load(candidate/f'raw-rank{rank}-step{step}.pt',map_location='cpu',weights_only=True))
            if ar.keys()!=br.keys():raise ValueError('raw parameter/state keys differ')
            for key in sorted(ar):
                x,y=ar[key],br[key]
                if (x is None)!=(y is None):raise ValueError(f'gradient presence mismatch {key}')
                if x is None:continue
                if (not isinstance(x,torch.Tensor) or not isinstance(y,torch.Tensor) or x.shape!=y.shape
                        or x.dtype!=y.dtype or not bool(torch.isfinite(x).all() and torch.isfinite(y).all())):
                    raise ValueError(f'invalid tensor shape/dtype/finite {key}')
                if digest(x)!=expected_digest(a['history'][step-1],key) or digest(y)!=expected_digest(b['history'][step-1],key):
                    raise ValueError(f'raw tensor digest mismatch {key}')
                xd=x.double();yd=y.double();diff=(xd-yd).abs()
                ref_sq=float((xd*xd).sum());diff_sq=float((diff*diff).sum())
                relative=math.sqrt(diff_sq/ref_sq) if ref_sq else (0.0 if diff_sq==0 else None)
                rows.append({'rank':rank,'step':step,'section':key[0],'name':key[1],'numel':x.numel(),
                             'different':int(torch.count_nonzero(diff)),
                             'max_abs':float(diff.max()) if diff.numel() else 0.0,
                             'ref_l2':math.sqrt(ref_sq),'diff_l2':math.sqrt(diff_sq),'relative_l2':relative})
    summary={}
    for section in sorted({x['section'] for x in rows}):
        selected=[x for x in rows if x['section']==section]
        ref_sq=sum(x['ref_l2']**2 for x in selected);diff_sq=sum(x['diff_l2']**2 for x in selected)
        summary[section]={'tensors':len(selected),'different_tensors':sum(x['different']>0 for x in selected),
                          'elements':sum(x['numel'] for x in selected),'different_elements':sum(x['different'] for x in selected),
                          'relative_l2':math.sqrt(diff_sq/ref_sq) if ref_sq else (0.0 if diff_sq==0 else None),
                          'max_abs':max((x['max_abs'] for x in selected),default=0.0),
                          'zero_reference_mismatches':sum(x['relative_l2'] is None for x in selected)}
    return {'scope':'synthetic WORLD2 magnitude diagnostic only; not a numeric pass or MFU',
            'runs':run_info,'summary':summary,
            'top_max_abs':sorted(rows,key=lambda x:x['max_abs'],reverse=True)[:30],
            'top_relative_l2':sorted((x for x in rows if x['relative_l2'] is not None),
                                     key=lambda x:x['relative_l2'],reverse=True)[:30]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();data=analyze(a.reference,a.candidate)
    with a.output.open('x',encoding='utf-8') as stream:json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'scope':data['scope'],'summary':data['summary']}))


if __name__=='__main__':main()
