"""Prepared zero-dropout TE module reproduction; NEVER run without a GPU guard.

Uses only shapes/offsets from a validated scoped tiny report and synthetic zero
Q/K/V tensors. It deliberately does not restore or advance RNG between calls.
It does not run model training or measure MFU. This source has not been tested
on GPU; execution requires a separately verified exclusive process/GPU guard.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

from flash_te_rng_repro_input import extract


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--scope',required=True)
    p.add_argument('--micro',type=int,default=0)
    p.add_argument('--arm',choices=('reference','candidate'),default='candidate')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if os.environ.get('FLASH_TE_RNG_REPRO_EXPLICIT')!='1':
        raise RuntimeError('explicit authorization and external GPU/process guard are required')
    if (not args.output.is_absolute() or not args.output.is_relative_to('/tmp')
            or args.output.exists() or args.output.resolve(strict=False)!=args.output):
        raise ValueError('output must be a new canonical node-local /tmp file')
    source=extract(json.loads(args.evidence.read_text()),arm=args.arm,micro=args.micro,name=args.scope)
    if source['backend']!='fused_attention':raise ValueError('observed backend was not FusedAttention')

    import torch
    import torch.distributed as dist
    from transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention import FP8GlobalStateManager
    from megatron.core import parallel_state,tensor_parallel
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.transformer_config import TransformerConfig
    from flash_rng_scope_observer import RNGScopeObserver,attention_metadata,fingerprint

    meta=source['attention'];qmeta,kmeta,vmeta=meta['qkv']
    if len(qmeta['shape'])!=3 or len(kmeta['shape'])!=3 or kmeta['shape']!=vmeta['shape']:
        raise ValueError('fixture requires recorded THD Q/K/V geometry')
    qheads=qmeta['shape'][1];kvheads=kmeta['shape'][1];head_dim=qmeta['shape'][2]
    if kmeta['shape'][2]!=head_dim:raise ValueError('unsupported mismatched head dimensions')
    hidden=64 if '.vision_model.' in args.scope else 128
    if (qheads,kvheads,head_dim,hidden) not in ((4,4,16,64),(8,2,32,128)):
        raise ValueError('geometry is not from the pinned tiny proxy')
    torch.cuda.set_device(0);device=torch.device('cuda',0)
    torch.random.default_generator.manual_seed(2026)
    dist.init_process_group('nccl')
    try:
        if dist.get_world_size()!=1:raise ValueError('isolated fixture requires a guarded single rank')
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,
                                                 expert_model_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(2026)
        config=TransformerConfig(num_layers=1,hidden_size=hidden,num_attention_heads=qheads,
              num_query_groups=kvheads,kv_channels=head_dim,hidden_dropout=0.0,attention_dropout=0.0,
              tensor_model_parallel_size=1,pipeline_model_parallel_size=1,context_parallel_size=1,
              bf16=True,params_dtype=torch.bfloat16)
        mask=AttnMaskType[meta['attn_mask_type'].rsplit('.',1)[-1]]
        attention=TEDotProductAttention(config,layer_number=1,attn_mask_type=mask,attention_type='self',
                                        pg_collection=ProcessGroupCollection.use_mpu_process_groups())
        attention.train()
        if FP8GlobalStateManager.is_fp8_enabled():raise RuntimeError("FP8 forbidden")
        if attention.attention_dropout!=0.0:raise RuntimeError('zero-dropout module contract changed')
        tensors=[torch.zeros(item['shape'],dtype=torch.bfloat16,device=device,requires_grad=True)
                 for item in (qmeta,kmeta,vmeta)]
        packed=PackedSeqParams(qkv_format='thd',
            cu_seqlens_q=torch.tensor(meta['cu_seqlens_q'],dtype=torch.int32,device=device),
            cu_seqlens_kv=torch.tensor(meta['cu_seqlens_kv'],dtype=torch.int32,device=device),
            max_seqlen_q=meta['max_seqlen_q'],max_seqlen_kv=meta['max_seqlen_kv'])
        modules={'@attention':attention}
        for name in ('flash_attention','fused_attention','unfused_attention'):
            module=getattr(attention,name,None)
            if not isinstance(module,torch.nn.Module):raise RuntimeError('missing TE backend module: '+name)
            modules['@attention.'+name]=module
        rows=[]
        for call in range(2):
            # No state is restored between these two identical synthetic calls.
            before=fingerprint(torch.cuda.get_rng_state(device))
            observer=RNGScopeObserver(lambda:torch.cuda.get_rng_state(device),describe=attention_metadata).attach(modules)
            try:output=attention(*tensors,None,mask,packed_seq_params=packed)
            finally:observer.close()
            after=fingerprint(torch.cuda.get_rng_state(device))
            child=[x for x in observer.events if x['name'].endswith(
                ('.flash_attention','.fused_attention','.unfused_attention'))]
            if len(child)!=1 or not child[0]['name'].endswith('.'+source['backend']):
                raise RuntimeError('isolated fixture selected a different TE backend')
            if FP8GlobalStateManager.is_fp8_enabled() or getattr(attention,'fp8',None) is not False:raise RuntimeError('FP8 state not disabled')
            if not bool(torch.isfinite(output).all()):raise RuntimeError('nonfinite TE output')
            rows.append({'call':call,'cuda_before':before,'cuda_after':after,
                         'rng_changed':before!=after,'fp8':False,'events':observer.events,'output_shape':list(output.shape)})
        result={'scope':'isolated synthetic zero-dropout TE; not model equivalence or MFU',
                'source_geometry':source,'calls':rows,'gradient_and_real_data':'NOT_TESTED'}
        with args.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
        dist.barrier();parallel_state.destroy_model_parallel()
    finally:dist.destroy_process_group()


if __name__=='__main__':main()
