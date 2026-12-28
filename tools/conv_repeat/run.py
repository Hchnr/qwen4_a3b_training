"""Repeat pinned causal-conv forward and backward on real pack geometry.

Input activations and upstream gradients are deterministic synthetic tensors;
this is not an end-to-end parity test or a performance benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

try:
    from .reference import deterministic_reference
except ImportError:
    # Running as a script gives this directory sys.path[0]. Megatron also has
    # a top-level `tools` package, so importing `tools.conv_repeat` is unsafe.
    from reference import deterministic_reference


WEIGHT_NAME='language_model.decoder.layers.60.self_attention.conv1d.weight'


def real_weight(attempt):
    pieces=[]
    for rank in range(8):
        root=attempt/'parity'/f'rank-{rank:05d}'
        if not (root/'complete.json').is_file(): raise ValueError('incomplete full-model baseline')
        meta=json.loads((root/'initial-weights.json').read_text())
        rows=[e for e in meta['entries'] if e['name']==WEIGHT_NAME]
        if len(rows)!=1:raise ValueError('missing layer 60 weight')
        row=rows[0]
        if (row['dtype'],row['global_shape'],row['shape'],row['global_offset']) != (
                'torch.bfloat16',[8192,1,4],[1024,1,4],[rank*1024,0,0]):
            raise ValueError('unexpected GDN FSDP weight layout')
        with (root/meta['binary']).open('rb') as f:
            f.seek(row['offset']); data=f.read(row['nbytes'])
        if len(data)!=8192 or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('initial GDN shard corrupt')
        pieces.append(data)
    raw=b''.join(pieces)
    return torch.from_numpy(np.frombuffer(raw,dtype='<u2').copy()).view(torch.bfloat16).reshape(8192,4), hashlib.sha256(raw).hexdigest()


def real_layouts(attempt):
    if (attempt/'exit').read_text().strip()!='0':raise ValueError('baseline did not exit cleanly')
    if json.loads((attempt/'integrity.json').read_text())['status']!='PASS':raise ValueError('baseline integrity failed')
    slots={}
    for path in sorted((attempt/'run'/'trace').glob('dp_rank_*.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row['iteration']!=1:continue
            key=(row['execution_rank'],row['execution_microbatch'])
            segments=tuple(row['segment_lengths'])
            if key in slots or not segments or min(segments)<=0 or sum(segments)!=16128:
                raise ValueError('invalid original pack route or boundaries')
            slots[key]={'execution_rank':key[0], 'execution_slot':key[1], 'owner_rank':row['rank'],
                        'owner_slot':row['global_id'], 'input_ids_hash':row['input_ids_hash'],
                        'pixel_hash':row['pixels_hash'], 'segment_lengths':segments}
    if set(slots)!={(rank,slot) for rank in range(8) for slot in range(4)}:
        raise ValueError('expected all 32 original execution routes')
    return [slots[key] for key in sorted(slots)]


def compare(name,a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError(f'{name} shape/dtype mismatch')
    aa,bb=a.reshape(-1),b.reshape(-1)
    diffs=0;max_abs=ss=base_sq=0.
    for start in range(0,aa.numel(),1_000_000):
        x=aa[start:start+1_000_000].double();y=bb[start:start+1_000_000].double()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError(f'nonfinite {name}')
        d=x-y;diffs+=int(torch.count_nonzero(d).item())
        if d.numel():max_abs=max(max_abs,float(d.abs().max().item()))
        ss+=float(torch.dot(d,d).item());base_sq+=float(torch.dot(x,x).item())
    return {'name':name,'elements':aa.numel(),'different':diffs,'max_abs':max_abs,
            'relative_l2':(ss/base_sq)**.5 if base_sq else (0. if not ss else None)}


def native(kernel, x, w, dy, offsets):
    from qwen_sft.megatron.gdn_conv import _packed_conv

    def no_fallback(**_):raise RuntimeError('native CUDA conv rejected production layout')
    y,_=_packed_conv(no_fallback,kernel,x,w,activation='silu',cu_seqlens=offsets)
    dx,dw=torch.autograd.grad(y,(x,w),dy)
    return y.detach(),dx.detach(),dw.detach()


def compare_triplet(a,b):
    return [compare(k,x,y) for k,x,y in zip(('y','dx','dw'),a,b,strict=True)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--attempt',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(9,0):raise RuntimeError('H100 required')
    from causal_conv1d import causal_conv1d_fn
    from qwen_sft.megatron.packing import action58_packed_seq_params
    weight,weight_hash=real_weight(args.attempt)
    layouts=real_layouts(args.attempt)
    output={'scope':'real layer-60 weight and all 32 original execution boundaries; synthetic x/dY, no FSDP reduction',
            'torch':torch.__version__,'device':torch.cuda.get_device_name(), 'weight_sha256':weight_hash,
            'original_model_shape':[1,16128,12352],'qkv_shape':[1,16128,8192], 'weight_shape':[8192,4],
            'activation':'silu', 'cases':[]}
    for i,layout in enumerate(layouts):
        torch.use_deterministic_algorithms(False)
        generator=torch.Generator(device='cuda').manual_seed(350000+i)
        # Preserve the original projected view, including its 12352-wide stride.
        projected=torch.randn((1,16128,12352),generator=generator,device='cuda',dtype=torch.bfloat16)
        x=projected[:,:,:8192].detach().requires_grad_()
        w=weight.to('cuda').detach().requires_grad_()
        dy=torch.randn((1,16128,8192),generator=generator,device='cuda',dtype=torch.bfloat16)
        metadata=action58_packed_seq_params(torch.empty((1,16128),device='cuda',dtype=torch.int64),
                                             layout['segment_lengths'],retain_host_offsets=True)
        offsets=metadata.cu_seqlens_q
        lengths=torch.tensor(layout['segment_lengths'],device='cuda',dtype=torch.int64)
        ids=torch.arange(len(layout['segment_lengths']),device='cuda',dtype=torch.int64).repeat_interleave(lengths)[None,:]
        one=native(causal_conv1d_fn,x,w,dy,offsets)
        two=native(causal_conv1d_fn,x,w,dy,offsets)
        entry={**layout,'seed':350000+i,'x_stride':list(x.stride()),'native_repeat':compare_triplet(one,two)}
        entry['native_repeat_dw_channel_shards']=[compare(f'dw_channels_{rank*1024}_{(rank+1)*1024}',
                                                           one[2][rank*1024:(rank+1)*1024],
                                                           two[2][rank*1024:(rank+1)*1024])
                                                   for rank in range(8)]
        try:
            torch.use_deterministic_algorithms(True)
            strict_a=native(causal_conv1d_fn,x,w,dy,offsets)
            strict_b=native(causal_conv1d_fn,x,w,dy,offsets)
            entry['native_torch_deterministic_flag_repeat']=compare_triplet(strict_a,strict_b)
            entry['native_flag_vs_default']=compare_triplet(one,strict_a)
            del strict_a,strict_b
        except RuntimeError as exc:
            entry['native_torch_deterministic_flag_error']=str(exc)
        torch.use_deterministic_algorithms(True)
        ref_a=deterministic_reference(x.detach(),w.detach(),dy,ids)
        ref_b=deterministic_reference(x.detach(),w.detach(),dy,ids)
        entry['reference_repeat']=compare_triplet(ref_a,ref_b)
        entry['native_vs_reference']=compare_triplet(one,ref_a)
        output['cases'].append(entry)
        print(json.dumps({'case':i, 'execution_rank':layout['execution_rank'],
                          'execution_slot':layout['execution_slot'], 'native_repeat':entry['native_repeat']}),flush=True)
        del projected,x,w,dy,one,two,ref_a,ref_b,ids,offsets,metadata
    torch.cuda.synchronize()
    with args.out.open('x') as f:json.dump(output,f,indent=2,allow_nan=False)
    print('DIAGNOSTIC COMPLETE',flush=True)


if __name__=='__main__':main()
