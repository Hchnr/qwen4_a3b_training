"""Compare WORLD16 EP8/EDP2 MFSDP-v2 probes by semantic expert ID and EDP replica.

Outputs are temporary testing artifacts containing local gradients and optimizer
states, not model checkpoints. Input files must come from the same isolated run.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import re
import torch

p=argparse.ArgumentParser()
p.add_argument('out',type=Path)
p.add_argument('layout',type=Path)
a=p.parse_args()
layout=json.loads(a.layout.read_text())['expert_mapping_hypothesis']

def load(mode):
    tensors={};reports=[]
    for rank in range(16):
        data=torch.load(a.out/f'{mode}-rank{rank}.pt',map_location='cpu',weights_only=False)
        report=data['report'];reports.append(report)
        if report['rank']!=rank or report['world']!=16 or report['mode']!=mode or not report['optimizer_step']:
            raise ValueError('rank report mismatch')
        for name,values in data['states'].items():
            match=re.search(r'(language_model\.decoder\.layers\.(\d+)|mtp\.decoder\.layers\.0)\.mlp\.experts\.(linear_fc[12]\.weight)(\d+)$',name)
            if match:
                layer=f'trunk.{match[2]}' if match[2] is not None else 'mtp.0'
                slot=int(match[4]); ep_rank=rank%8; replica=rank//8
                semantic=ep_rank*2+slot if mode=='baseline' else layout[layer][ep_rank][slot]
                key=('expert',layer,match[3],semantic,replica)
            else:
                key=('sharded',name,rank)
            if key in tensors:raise ValueError(f'duplicate state key {key}')
            tensors[key]=values
    return tensors,reports

base,br=load('baseline'); placed,pr=load('placed')
if base.keys()!=placed.keys():
    raise ValueError(f'state inventory mismatch, base_only={list(base.keys()-placed.keys())[:3]}, placed_only={list(placed.keys()-base.keys())[:3]}')
groups=defaultdict(lambda:{'num_tensors':0,'numel':0,'diff_sq':0.0,'ref_sq':0.0,'max_abs':0.0})
for key in base:
    for field in ('grad','weight','master','m','v'):
        b, x=base[key][field],placed[key][field]
        if (b is None)!=(x is None):raise ValueError(f'gradient presence mismatch {key}')
        if b is None:continue
        if b.shape!=x.shape or not bool(torch.isfinite(b).all() and torch.isfinite(x).all()):
            raise ValueError(f'invalid value {key}/{field}')
        b,x=b.double(),x.double(); diff=(b-x).abs(); group=groups[f'{key[0]}_{field}']
        group['num_tensors']+=1;group['numel']+=b.numel()
        group['diff_sq']+=float((diff*diff).sum());group['ref_sq']+=float((b*b).sum())
        if diff.numel():group['max_abs']=max(group['max_abs'],float(diff.max()))
    if base[key]['step']!=placed[key]['step']:raise ValueError(f'optimizer step mismatch {key}')
for key,g in groups.items():
    g['relative_l2']=(g['diff_sq']/max(g['ref_sq'],1e-60))**.5
    if key.endswith('_grad') and g['ref_sq']>0 and g['relative_l2']>.05:
        raise ValueError(f'gradient tolerance failed {key}: {g}')
    if key.endswith('_master') and g['max_abs']>.0021:
        raise ValueError(f'Adam master update tolerance failed {key}: {g}')
for b,x in zip(br,pr,strict=True):
    if abs(b['reported_grad_norm'] - x['reported_grad_norm']) > .05 * b['reported_grad_norm']:
        raise ValueError(f'clipping norm mismatch rank={b["rank"]}')
    for i,(u,v) in enumerate(zip(b['losses'],x['losses'],strict=True)):
        if abs(u-v)>max(1e-4,.01*abs(u)):raise ValueError(f'loss mismatch rank={b["rank"]} mb={i}: {u} {v}')
    if b['route_calls']!=x['route_calls'] or min(x['route_calls'])<2 or max(x['route_calls'])<4:
        raise ValueError(f'router recomputation hook count mismatch rank={b["rank"]}')
result={'status':'PASS','ranks':16,'baseline_reports':br,'placed_reports':pr,'groups':groups,
        'limits':{'grad_relative_l2':.05,'master_max_abs':.0021,'loss':'max(1e-4, 1% relative)'},
        'limitations':['synthetic tiny model EP8/EDP2, not full model or real data',
                       'float tolerance comparison, no checkpoint/resume or MFU']}
(a.out/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':'PASS','state_keys':len(base),'groups':groups},indent=2))
