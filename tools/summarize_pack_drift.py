"""Summarize complete token/vision drift, including supervision partitions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def summarize(reference, candidate, steps=3, world_size=8):
    results = []
    for step in range(1, steps + 1):
        supervised, unsupervised = [], []
        vsq = rsq = csq = 0.0
        vmax = 0.0
        vmax_loc = None
        for rank in range(world_size):
            for slot in range(4):
                name=f'step-{step:03d}-slot-{slot:02d}.pt'
                x,y=(torch.load(Path(root)/f'pack-rank-{rank:05d}'/name, map_location='cpu', weights_only=True, mmap=True)
                     for root in (reference,candidate))
                for key in ('input_ids','labels','loss_mask','positions','image_grid'):
                    if not torch.equal(x[key],y[key]): raise ValueError(f'changed input {key} rank={rank} {name}')
                if any(x[k]!=y[k] for k in ('segment_lengths','logical_segment_lengths')):
                    raise ValueError('changed packed boundaries')
                if x['ce_rows'].shape!=y['ce_rows'].shape or x['ce_rows'].shape!=x['loss_mask'].shape:
                    raise ValueError('invalid CE or mask shape')
                d=(x['ce_rows'].float()-y['ce_rows'].float()).abs()
                mask=x['loss_mask'].bool()
                supervised.append(d[mask].numpy());unsupervised.append(d[~mask].numpy())
                if len(x['vision'])!=len(y['vision']) or not x['vision']:
                    raise ValueError('missing visual outputs')
                for k,(a,b) in enumerate(zip(x['vision'],y['vision'],strict=True)):
                    if a.shape!=b.shape or a.dtype!=b.dtype: raise ValueError('visual output geometry mismatch')
                    a,b=a.reshape(-1),b.reshape(-1)
                    for start in range(0,a.numel(),1_000_000):
                        xx=a[start:start+1_000_000].double(); yy=b[start:start+1_000_000].double()
                        if not torch.isfinite(xx).all() or not torch.isfinite(yy).all():raise ValueError('nonfinite visual output')
                        delta=xx-yy; local=float(delta.abs().max()) if delta.numel() else 0.
                        if local>vmax:
                            vmax=local; vmax_loc={'rank':rank,'slot':slot,'tensor':k,'flat_index':start+int(delta.abs().argmax())}
                        vsq+=float(torch.dot(delta,delta));rsq+=float(torch.dot(xx,xx));csq+=float(torch.dot(yy,yy))
        def describe(arrays):
            values=np.concatenate(arrays)
            if not np.isfinite(values).all() or not values.size: raise ValueError('nonfinite or empty CE population')
            return {'count':int(values.size),'different':int(np.count_nonzero(values)),
                    'median_abs':float(np.quantile(values,.5)),'p99_abs':float(np.quantile(values,.99)),
                    'max_abs':float(values.max())}
        results.append({'step':step,'supervised_ce':describe(supervised),'unsupervised_ce':describe(unsupervised),
                        'vision':{'reference_l2':math.sqrt(rsq),'candidate_l2':math.sqrt(csq),
                                  'relative_l2':math.sqrt(vsq/rsq) if rsq else None,
                                  'max_abs':vmax,'max_location':vmax_loc}})
    return {'scope':'all DP8 original pack slots; mask partitions include padding as unsupervised','steps':results}


def main():
    p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); result=summarize(a.reference,a.candidate)
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
