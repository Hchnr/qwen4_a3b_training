#!/usr/bin/env python3
"""Real head/real masks with pinned Megatron + TE remainder optimizer; synthetic hidden."""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import gc
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/vision_group_recompute_gate'))
import gate as common


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(2,4096,device='cuda',dtype=torch.bfloat16)
        self.decoder=nn.Module()
        self.decoder.layers=nn.Sequential(nn.Linear(4096,4096,bias=False,device='cuda',dtype=torch.bfloat16))
        self.output_layer=nn.Linear(4096,248320,bias=False,device='cuda',dtype=torch.bfloat16)
        self.config=SimpleNamespace(use_mup=False,mtp_num_layers=None)
        self.share_embeddings_and_output_weights=False

    def forward(self,hidden,*,labels=None,packed_seq_params=None,output_processor=None,output_processor_context=None):
        hidden=self.decoder.layers(hidden) + self.embedding(torch.zeros((),dtype=torch.int64,device=hidden.device))
        return output_processor(hidden_states=hidden,output_layer=self.output_layer,labels=labels,
                                context=output_processor_context)


class Model(nn.Module):
    def __init__(self):
        super().__init__();self.language_model=Language();self._fsdp_modules={nn.Linear,nn.Embedding}

    def forward(self,hidden,labels,mask):
        return self.language_model(hidden,labels=labels,
                  packed_seq_params=SimpleNamespace(action58_head_loss_mask=mask))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()



def same_bytes(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))



def reconstruct(param,remainder):
    if param.dtype!=torch.bfloat16 or remainder.dtype!=torch.int16 or param.shape!=remainder.shape:
        raise ValueError('invalid TE remainder tensor')
    high=param.contiguous().view(torch.int16).int()-(remainder<0).int()
    return ((high<<16)|(remainder.int()&0xFFFF)).view(torch.float32)


def compare(a,b):
    """Exact full-coordinate L2 and max abs, streaming to bound transient host memory."""
    if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('comparison shape/dtype mismatch')
    a,b=a.reshape(-1),b.reshape(-1);err2=ref2=0.;max_abs=0.;bad=0
    for begin in range(0,a.numel(),1_000_000):
        x=a[begin:begin+1_000_000].double();y=b[begin:begin+1_000_000].double()
        bad+=int((~torch.isfinite(x)).sum().item()+(~torch.isfinite(y)).sum().item())
        if bad:break
        diff=x-y;err2+=diff.square().sum().item();ref2+=y.square().sum().item()
        max_abs=max(max_abs,diff.abs().max().item() if diff.numel() else 0.)
    if bad:return {'nonfinite':bad,'max_abs':None,'relative_l2':None,'reference_l2':None,'pass':False}
    err,ref=math.sqrt(err2),math.sqrt(ref2)
    return {'nonfinite':0,'max_abs':max_abs,'relative_l2':err/max(ref,1e-30),'reference_l2':ref,
            'pass':err<=.015*ref+1e-8*math.sqrt(a.numel())}


class GateMismatch(RuntimeError):
    def __init__(self,detail):
        super().__init__(json.dumps(detail,sort_keys=True));self.detail=detail


def check_lane_value(kind, expected, observed, coordinate, distributed_any):
    if distributed_any(expected!=observed):
        raise GateMismatch({'kind':kind,'coordinate':coordinate,'expected':expected,'observed':observed})


def make_direct_counter(native,counts,head_numel=248320*4096):
    def direct(comm,output_tensor,input_tensor,group,async_op=False):
        if output_tensor.numel()==head_numel:counts['direct_head_ag']+=1
        return native(comm,output_tensor,input_tensor,group,async_op=async_op)
    return direct


def run_lane(rank,device,weights,packs,resident,updates,corrupt=False,expected_initial=None,expected_rng=None,negative_mode=None):
    import torch.distributed as dist
    from megatron.core import tensor_parallel
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule, _torch_fsdp2_adam_storage
    from qwen_sft.megatron.head_residency_integration import _OptimizerTransaction
    from megatron.core import optimizer as megatron_optimizer
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.optimizer.optimizer import ChainedOptimizer, FP32Optimizer
    from transformer_engine.pytorch.optimizers import FusedAdam
    from qwen_sft.megatron.linear_ce import enable_masked_head
    torch.manual_seed(143);tensor_parallel.model_parallel_cuda_manual_seed(143)
    stage=Model().train()
    with torch.no_grad():stage.language_model.output_layer.weight.copy_(weights)
    copied=stage.language_model.output_layer.weight.detach().cpu().contiguous()
    if not same_bytes(copied,weights):
        raise RuntimeError('real head copy differs from checkpoint')
    del copied
    enable_masked_head([stage],chunk_rows=4096)
    cfg=SimpleNamespace(transformer_impl='transformer_engine',recompute_granularity='full')
    ddp=SimpleNamespace(reshard_after_forward=True,finalize=lambda:None)
    observations={};micro=[];rng={};counts={'ag':0,'rs':0,'direct_head_ag':0,'direct_head_copy_out':0}
    norm=sum(int(p['mask'].sum().item()) for p in packs)
    if not norm:raise ValueError('empty supervision')
    initial_hash=hashlib.sha256()
    for name,p in stage.named_parameters():
        initial_hash.update(name.encode());initial_hash.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    digest=initial_hash.hexdigest()
    all_digests=[None]*2;dist.all_gather_object(all_digests,digest)
    check_lane_value('initial_rank_agreement',all_digests[0],all_digests[1],None,common._distributed_any)
    if expected_initial is not None:
        check_lane_value('initial_lane_sha256',expected_initial,digest,None,common._distributed_any)
    torch.cuda.reset_peak_memory_stats(device)
    with ExitStack() as stack:
        stack.enter_context(_torch_fsdp2_dense_schedule(forward_prefetch=False,accumulate_layers=0,
            accumulate_vision=False,retain_output_parameters_sync=resident,
            skip_masked_head_backward_unshard=True,single_weight_all_gather=True,defer_output_prefetch=True))
        wrapper=native.TorchFullyShardedDataParallel(cfg,ddp,stage,process_group=dist.group.WORLD)
        head=stage.language_model.output_layer
        stack.enter_context(_torch_fsdp2_adam_storage(bf16_moments=False,master_remainders=True))
        records=list(stage.named_parameters())
        groups={0.:[],.1:[]}
        for name,param in records:
            groups[0. if param.ndim==1 or name.endswith('.bias') else .1].append(param)
        raw=megatron_optimizer.Adam([{'params':ps,'weight_decay':wd} for wd,ps in groups.items() if ps],
                                    lr=1e-5,betas=(.9,.95),eps=1e-8,adam_w_mode=True)
        opt_cfg=OptimizerConfig(optimizer='adam',lr=1e-5,bf16=True,params_dtype=torch.bfloat16,
                                use_distributed_optimizer=False,clip_grad=1.,adam_beta1=.9,
                                adam_beta2=.95,adam_eps=1e-8,weight_decay=.1)
        child=megatron_optimizer.Float16OptimizerWithFloat16Params(raw,opt_cfg,None,None)
        checked_fp32=[]
        native_raw_step=raw.step
        def checked_raw_step(*args,**kwargs):
            values=[p.decoupled_grad for _,p in records if getattr(p,'decoupled_grad',None) is not None]
            if not values or any(v.dtype!=torch.float32 or common._local(v).device.type!='cuda' for v in values):
                raise RuntimeError('TE optimizer requires actual GPU FP32 decoupled gradients')
            checked_fp32.append(len(values))
            return native_raw_step(*args,**kwargs)
        raw.step=checked_raw_step
        optim=ChainedOptimizer([child])
        if (type(optim) is not ChainedOptimizer or not isinstance(child,FP32Optimizer)
                or not isinstance(raw,FusedAdam) or not raw.store_param_remainders or not raw.master_weights
                or not raw.use_decoupled_grad):raise RuntimeError('unexpected native Megatron/TE optimizer chain')
        initial={name:common._local(p).detach().cpu().float().clone() for name,p in records}
        transaction=_OptimizerTransaction(stage._q35_parameter_only_residency_guard,wrapper,optim,child,raw) if resident else None
        from qwen_sft.megatron.fsdp_single_all_gather import _OutputAllGather
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fsdp_groups
        head_group,=head._get_fsdp_state()._fsdp_param_groups
        head_fsdp_param,=head_group.fsdp_params
        installed_copy_out=fsdp_groups.foreach_all_gather_copy_out
        def copy_out(result,params,group):
            if len(params)==1 and params[0] is head_fsdp_param:
                if params[0].all_gather_outputs and result.all_gather_output is params[0].all_gather_outputs[0]:
                    counts['direct_head_copy_out']+=1
            return installed_copy_out(result,params,group)
        native_ag,native_rs=dist.all_gather_into_tensor,dist.reduce_scatter_tensor
        direct=make_direct_counter(_OutputAllGather.__call__,counts)
        def ag(output,*args,**kw):
            if output.numel()==248320*4096:counts['ag']+=1
            return native_ag(output,*args,**kw)
        def rs(output,*args,**kw):
            inp=kw.get('input',args[0] if args else None)
            if inp is not None and inp.numel()==248320*4096:counts['rs']+=1
            return native_rs(output,*args,**kw)
        stack.enter_context(patch.object(fsdp_groups,'foreach_all_gather_copy_out',new=copy_out))
        stack.enter_context(patch.object(_OutputAllGather,'__call__',new=direct))
        stack.enter_context(patch.object(dist,'all_gather_into_tensor',new=ag))
        stack.enter_context(patch.object(dist,'reduce_scatter_tensor',new=rs))
        for step in range(updates):
            wrapper.zero_grad_buffer();optim.zero_grad()
            for slot in range(4):
                print(json.dumps({'event':'microbatch_start','rank':rank,'resident':resident,'step':step,'slot':slot}),flush=True)
                pack=next(p for p in packs if p['rank']==rank and p['slot']==slot)
                labels=pack['labels'].to(device=device,dtype=torch.int64)
                mask=pack['mask'].to(device=device)
                generator=torch.Generator(device=device).manual_seed(10007+1000*step+rank*100+slot)
                x=(torch.randn((16128,1,4096),device=device,dtype=torch.bfloat16,generator=generator)*.01).requires_grad_()
                rows,loss=wrapper(x,labels,mask)
                if not torch.isfinite(rows).all() or not torch.isfinite(loss):raise RuntimeError(f'nonfinite output at step={step}, slot={slot}')
                (loss*(2./norm)).backward()
                if common._distributed_any(common._tensors_have_nonfinite(common._local(p.grad) for _,p in records if p.grad is not None)):
                    raise RuntimeError(f'nonfinite gradient at step={step}, slot={slot}')
                group,=head._get_fsdp_state()._fsdp_param_groups
                if group.is_unsharded!=(resident and slot<3):raise RuntimeError('head residency state mismatch')
                fsdp_param,=group.fsdp_params
                if not group.reduce_grads or fsdp_param.sharded_param.grad is None:
                    raise RuntimeError('head did not sync the microbatch gradient')
                if corrupt and step==0 and slot==1:
                    fsdp_param.sharded_param.grad.to_local().zero_()
                observations[f'{step}/{slot}/head_shard_grad']=fsdp_param.sharded_param.grad.to_local().detach().cpu().clone()
                observations[f'{step}/{slot}/rows']=rows.detach().cpu().clone()
                observations[f'{step}/{slot}/loss']=loss.detach().cpu().clone()
                observations[f'{step}/{slot}/input_grad']=x.grad.detach().cpu().clone()
                rng[f'{step}/{slot}']=common._rng_digest()
                if expected_rng is not None:
                    check_lane_value('rng',expected_rng[f'{step}/{slot}'],rng[f'{step}/{slot}'],
                                     {'step':step,'slot':slot},common._distributed_any)
                micro.append({'step':step,'slot':slot,'head_ag':counts['ag'],'head_rs':counts['rs'],
                              'unsharded':group.is_unsharded,'reduced_grad':True})
                if negative_mode=='early_zero' and step==0 and slot==0:
                    try:optim.zero_grad()
                    except RuntimeError as exc:
                        if transaction is None or not transaction.guard.failed or 'zero_grad outside clean' not in str(exc):raise
                        return {},{'guard_detected':True,'mode':'early_zero','error':str(exc)}
                    raise RuntimeError('early zero_grad guard failed to reject mutation')
            for name,param in records:
                if param.grad is None:raise RuntimeError(f'missing grad {name}')
                observations[f'{step}/grad/{name}']=common._local(param.grad).detach().cpu().clone()
            if negative_mode=='skipped_step' and step==0:
                child.prepare_grads=lambda:True
                try:optim.step()
                except RuntimeError as exc:
                    if transaction is None or not transaction.guard.failed or 'skipped' not in str(exc):raise
                    return {},{'guard_detected':True,'mode':'skipped_step','error':str(exc)}
                raise RuntimeError('skipped optimizer step guard did not reject')
            success,grad_norm,_=optim.step()
            if success is not True:raise RuntimeError('native Megatron optimizer skipped update')
            norm_value=float(common._local(grad_norm)) if isinstance(grad_norm,torch.Tensor) else float(grad_norm)
            if not math.isfinite(norm_value):raise RuntimeError('nonfinite native optimizer gradient norm')
            observations[f'{step}/grad_norm']=torch.tensor([norm_value],dtype=torch.float64)
            for name,param in records:
                weight=common._local(param).detach().cpu().clone()
                state=raw.state[param]
                remainder=common._local(state['master_param']).detach().cpu().clone()
                if remainder.dtype!=torch.int16:raise RuntimeError('TE master remainder is not int16')
                master=reconstruct(weight,remainder)
                observations[f'{step}/weight/{name}']=weight
                observations[f'{step}/remainder/{name}']=remainder
                observations[f'{step}/master/{name}']=master
                observations[f'{step}/update/{name}']=master-initial[name]
                for key in ('exp_avg','exp_avg_sq'):
                    value=common._local(state[key]).detach().cpu().clone()
                    if value.dtype!=torch.float32:raise RuntimeError('TE Adam moment is not FP32')
                    observations[f'{step}/{key}/{name}']=value
        if len(checked_fp32)!=updates:raise RuntimeError('TE optimizer did not run once per update')
        if transaction is not None:transaction.close()
        peak={'allocated':torch.cuda.max_memory_allocated(device),'reserved':torch.cuda.max_memory_reserved(device)}
    optimizer_chain=[type(optim).__name__,type(child).__name__,type(raw).__name__]
    del wrapper,stage,optim,records,initial,raw,child,transaction
    torch.cuda.synchronize();dist.barrier();torch.cuda.empty_cache()
    expected={'ag':updates if resident else updates*4,'rs':updates*4,
              'direct_head_ag':updates if resident else updates*4,
              'direct_head_copy_out':updates if resident else updates*4}
    if counts!=expected:raise RuntimeError(f'head collective mismatch: {counts} vs {expected}')
    return observations,{'initial_sha256':digest,'counts':counts,'microbatches':micro,'peak':peak,'rng':rng,
                         'optimizer_chain':optimizer_chain,
                         'gpu_fp32_decoupled_grad_tensors_per_update':checked_fp32}


def compare_bundles(candidate,reference):
    if candidate.keys()!=reference.keys():raise RuntimeError('snapshot keys differ')
    return {name:compare(t,reference[name]) for name,t in candidate.items()}



def evaluate_lanes(base,execute,distributed_any,updates=3):
    """Never start a candidate after baseline mismatch; return a serializable diagnosis."""
    try:
        a,am=execute(False,updates)
        b,bm=execute(False,updates,expected_initial=am['initial_sha256'],expected_rng=am['rng'])
        baseline=compare_bundles(b,a);del b
        baseline_bad=distributed_any(any(not x['pass'] for x in baseline.values()))
    except GateMismatch as exc:
        return {**base,'status':'INCONCLUSIVE_BASELINE','hard_mismatch':exc.detail}
    except Exception as exc:
        return {**base,'status':'HARD_ERROR_BASELINE','error_type':type(exc).__name__,
                'error':str(exc),'traceback':traceback.format_exc()}
    result={**base,'baseline':baseline,'lane_A':am,'lane_B':bm}
    if baseline_bad:
        result['status']='INCONCLUSIVE_BASELINE'
        return result
    try:
        c,cm=execute(True,updates,expected_initial=am['initial_sha256'],expected_rng=am['rng'])
        candidate=compare_bundles(c,a);del c
        failed=distributed_any(any(not x['pass'] for x in candidate.values()))
    except GateMismatch as exc:
        return {**result,'status':'FAIL_CANDIDATE_HARD_ERROR','hard_mismatch':exc.detail}
    except Exception as exc:
        return {**result,'status':'HARD_ERROR_CANDIDATE','error_type':type(exc).__name__,
                'error':str(exc),'traceback':traceback.format_exc()}
    result.update(candidate=candidate,lane_C=cm,status='FAIL_CANDIDATE' if failed else 'PASS_LOCAL')
    if not failed:
        try:
            bad,negative_meta=execute(True,1,corrupt=True)
            negative=compare(bad['0/1/head_shard_grad'],a['0/1/head_shard_grad']);del bad
            negative_failed=distributed_any(negative['pass'])
            result.update(negative_control=negative,negative_lane=negative_meta)
            if negative_failed:result['status']='FAIL_NEGATIVE_CONTROL'
            else:
                guard_results={}
                for mode in ('early_zero','skipped_step'):
                    _,guard_meta=execute(True,1,negative_mode=mode)
                    if distributed_any(not guard_meta.get('guard_detected',False)):
                        raise RuntimeError(f'guard negative control not detected: {mode}')
                    guard_results[mode]=guard_meta
                result['guard_negative_controls']=guard_results
        except Exception as exc:
            result.update(status='HARD_ERROR_NEGATIVE_CONTROL',error_type=type(exc).__name__,
                          error=str(exc),traceback=traceback.format_exc())
    return result

def main():
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator,destroy_num_microbatches_calculator
    parser=argparse.ArgumentParser()
    parser.add_argument('--head',type=Path,required=True);parser.add_argument('--head-sha',required=True)
    parser.add_argument('--fixture',type=Path,required=True);parser.add_argument('--fixture-sha',required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--updates',type=int,default=3)
    args=parser.parse_args()
    if int(os.environ['WORLD_SIZE'])!=2 or args.updates!=3:raise ValueError('requires 2 ranks, 3 updates')
    rank=int(os.environ['RANK']);device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability()!=(9,0):raise ValueError('requires H100')
    dist.init_process_group('nccl',timeout=timedelta(minutes=45));parallel_state.initialize_model_parallel()
    init_num_microbatches_calculator(rank,global_batch_size=8,micro_batch_size=1,data_parallel_size=2)
    try:
        if sha(args.head)!=args.head_sha or sha(args.fixture)!=args.fixture_sha:raise ValueError('input SHA mismatch')
        weights=torch.load(args.head,map_location='cpu',weights_only=True)
        fixture=torch.load(args.fixture,map_location='cpu',weights_only=True)
        packs=fixture['packs']
        if weights.shape!=(248320,4096) or weights.dtype!=torch.bfloat16:raise ValueError('wrong real head')
        if {(p['rank'],p['slot']) for p in packs}!={(r,s) for r in range(2) for s in range(4)}:
            raise ValueError('wrong real pack coordinates')
        base={'rank':rank,'world':2,'head_sha256':args.head_sha,'fixture_sha256':args.fixture_sha,
              'updates':args.updates,'limitations':'Real head and Action58 labels/masks, synthetic hidden and surrounding '
              'layers, two ranks, actual Megatron chained optimizer + TE FusedAdam master remainders, repeated fixture, not full model or performance.'}
        args.out.mkdir(parents=True,exist_ok=True)
        def persist(result):
            with (args.out/f'rank-{rank}.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        def execute(resident,updates,**kw):
            try:return run_lane(rank,device,weights,packs,resident,updates,**kw)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        result=evaluate_lanes(base,execute,common._distributed_any,args.updates)
        persist(result)
        print(json.dumps({'rank':rank,'status':result['status']}),flush=True)
        if result['status']!='PASS_LOCAL':raise RuntimeError(result['status'])
    finally:
        destroy_num_microbatches_calculator();parallel_state.destroy_model_parallel();dist.destroy_process_group()

if __name__=='__main__':main()
