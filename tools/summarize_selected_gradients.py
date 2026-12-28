"""Describe selected full-rank first-step gradients; makes no acceptance decision."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

NAMES=(
 'language_model.output_layer.weight',
 'language_model.decoder.layers.62.self_attention.linear_qkv.weight',
 'language_model.decoder.layers.60.self_attention.conv1d.weight',
 'language_model.decoder.layers.60.self_attention.in_proj.weight',
 'language_model.decoder.layers.63.mlp.linear_fc1.weight',
 'vision_model.decoder.layers.0.self_attention.linear_qkv.weight',
 'vision_model.decoder.layers.26.mlp.linear_fc1.weight',
 'vision_model.merger.linear_fc2.weight',
)


def summarize(roots, *, world_size=8):
    if len(roots)!=3:raise ValueError('expected A, B and paired')
    output=[]
    for name in NAMES:
        aggregate=[{'different':0,'nonfinite':0,'max_abs':0.,'sum_squared':0.,'reference_squared':0.,
                    'reference_zeros':0,'candidate_zeros':0,'elements':0,'ranks':[]} for _ in range(2)]
        for rank in range(world_size):
            items=[]
            for root in roots:
                directory=Path(root)/f'rank-{rank:05d}'
                if not (directory/'complete.json').is_file():raise ValueError('incomplete snapshot')
                meta=json.loads((directory/'step-001-grad.json').read_text())
                if meta['rank']!=rank or meta['stage']!='step-001-grad' or Path(meta['binary']).name!=meta['binary']:
                    raise ValueError('invalid gradient manifest')
                entry=[e for e in meta['entries'] if e['name']==name]
                if len(entry)!=1 or entry[0]['dtype']!='torch.float32':raise ValueError(f'missing FP32 gradient {name}')
                items.append((directory/meta['binary'],entry[0]))
            ref=items[0][1]
            if any(any(e[k]!=ref[k] for k in ('shape','global_shape','global_offset','numel','nbytes')) for _,e in items[1:]):
                raise ValueError(f'shard geometry mismatch {name}')
            if ref['nbytes'] != 4*ref['numel']:raise ValueError('invalid shard size')
            streams=[path.open('rb') for path,_ in items]
            hashes=[hashlib.sha256() for _ in items]
            stats=[{'different':0,'nonfinite':0,'max_abs':0.,'sum_squared':0.,'reference_squared':0.,
                    'reference_zeros':0,'candidate_zeros':0,'elements':0} for _ in range(2)]
            try:
                for stream,(_,entry) in zip(streams,items,strict=True):stream.seek(entry['offset'])
                for start in range(0,ref['numel'],1_000_000):
                    count=min(1_000_000,ref['numel']-start);arrays=[]
                    for i,stream in enumerate(streams):
                        raw=stream.read(4*count)
                        if len(raw)!=4*count:raise ValueError('truncated gradient shard')
                        hashes[i].update(raw);arrays.append(np.frombuffer(raw,dtype='<f4').astype(np.float64))
                    for i in range(2):
                        x,y=arrays[0],arrays[i+1];finite=np.isfinite(x)&np.isfinite(y)
                        a,b=x[finite],y[finite];delta=a-b;s=stats[i]
                        s['nonfinite']+=int((~finite).sum());s['elements']+=count
                        s['reference_zeros']+=int(np.count_nonzero(a==0));s['candidate_zeros']+=int(np.count_nonzero(b==0))
                        s['different']+=int(np.count_nonzero(delta))
                        if delta.size:s['max_abs']=max(s['max_abs'],float(np.abs(delta).max()))
                        s['sum_squared']+=float(np.dot(delta,delta));s['reference_squared']+=float(np.dot(a,a))
                if any(h.hexdigest()!=e['sha256'] for h,(_,e) in zip(hashes,items,strict=True)):
                    raise ValueError(f'gradient SHA mismatch {name}')
            finally:
                for stream in streams:stream.close()
            for agg,stat in zip(aggregate,stats,strict=True):
                for k in ('different','nonfinite','sum_squared','reference_squared','reference_zeros','candidate_zeros','elements'):
                    agg[k]+=stat[k]
                agg['max_abs']=max(agg['max_abs'],stat['max_abs'])
                stat['relative_l2']=(math.sqrt(stat['sum_squared']/stat['reference_squared']) if stat['reference_squared']
                                     else (0. if not stat['sum_squared'] else None))
                agg['ranks'].append({'rank':rank,**stat})
        for key,agg in zip(('A_vs_B','A_vs_paired'),aggregate,strict=True):
            agg['relative_l2']=(math.sqrt(agg['sum_squared']/agg['reference_squared']) if agg['reference_squared']
                                else (0. if not agg['sum_squared'] else None))
            output.append({'name':name,'comparison':key,**agg})
    return {'scope':'first-step selected full tensors, all DP rank shards, SHA verified; description only', 'tensors':output}


def main():
    p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('baseline_b',type=Path)
    p.add_argument('paired',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=summarize([a.reference,a.baseline_b,a.paired])
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
