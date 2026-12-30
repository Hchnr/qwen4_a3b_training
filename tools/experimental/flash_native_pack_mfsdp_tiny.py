"""Real Megatron MFSDP v2 BF16 tiny: GA4 vs one longer packed forward.

EXPERIMENTAL SCRIPT ONLY; this file is not wired into a recipe or a launcher.
It is intentionally fail-closed. Run only under a separately verified, exclusive
multi-GPU guard. Its thresholds are fixed before running. A pass is not a 180B
or MFU result, and QSA may use the dense tiny fallback.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from transformers import Qwen4ExpConfig
from megatron.bridge import AutoBridge
from megatron.bridge.models.qwen.qwen4_moe.validation.proxy import proxy_config
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.bridge.models.qwen.qwen3.modeling.utils import Qwen3VLVisionRotaryEmbedding
from megatron.core import parallel_state, tensor_parallel
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2, sync_model_weights_from_main_weights
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.router import TopKRouter
from qwen_sft.megatron.flash_next.host_init import world_engram_cpu_initialization
from qwen_sft.megatron.flash_next.trainability import enable_flash_next_full_sft
from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
from qwen_sft.megatron.flash_next.recompute import enable_flash_next_recompute
from qwen_sft.megatron.flash_next.forward_step import flash_next_forward_step
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput
from qwen_sft.megatron.flash_next.update_batch import LossCounts, batch_loss_counts
from qwen_sft.megatron.flash_next.builder import build_flash_next_vl_model
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths
from qwen_sft.megatron.fsdp_optimizer import make_cpu_fsdp_optimizer
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedOptimizer
from flash_native_pack_group import pack_group
from flash_rng_scope_observer import RNGScopeObserver, attention_metadata
from flash_native_pack_gate import (buffer_changes, compare_tensor, compare_valid_routes,
                                    rng_fingerprint_changes, small_tensor_difference, small_tensor_record,
                                    warm_vision_rotary)

# Fixed prior to any GPU run; no automatic tolerance adjustment.
GRAD_REL=0.05
M_REL=0.05
V_REL=0.10
WEIGHT_REL=0.01
WEIGHT_MAX=0.0021
ABS_FLOOR=1e-7
LOSS_RTOL=0.005
LOSS_ATOL=1e-5
ROUTE_REQUIRES_EXACT=True
SEQ=96
GA=4


def local(value):
    return value.to_local() if isinstance(value,DTensor) else value


def _digest_tensor(value):
    tensor=local(value).detach().contiguous().cpu()
    return hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _sample_fingerprint(batches):
    return [{'physical':b.lengths.physical,'segments':tuple(b.segment_lengths),
             'tensors':{name:_digest_tensor(getattr(b,name)) for name in
                        ('input_ids','labels','loss_mask','position_ids','pixel_values','image_grid_thw')}}
            for b in batches]


def _weights_fingerprint(snapshot,names):
    digest=hashlib.sha256()
    for parameter,tensor in sorted(snapshot.items(),key=lambda x:names[id(x[0])]):
        name=names[id(parameter)]
        digest.update(json.dumps((name,str(tensor.dtype),tuple(tensor.shape),_digest_tensor(tensor)),
                                 separators=(',',':')).encode())
    return digest.hexdigest()


def _parameter_fingerprint(module):
    digest=hashlib.sha256()
    for name,p in sorted(module.named_parameters()):
        tensor=local(p)
        digest.update(json.dumps((name,str(tensor.dtype),tuple(tensor.shape),_digest_tensor(tensor)),
                                 separators=(',',':')).encode())
    return digest.hexdigest()


def _rng_fingerprint(state):
    return {'cpu':_digest_tensor(state[0]),'cuda':_digest_tensor(state[1]),
            'tracker':{key:_digest_tensor(value) for key,value in sorted(state[2].items())}}


def _make_batch(rank,micro,model_config):
    generator=torch.Generator(device='cpu').manual_seed(312+rank*29+micro)
    physical=(88,80,72,64)[micro]
    first=physical//2
    ids=torch.randint(20,120,(1,SEQ),generator=generator)
    for start in (0,first):
        ids[0,start+1]=model_config.vision_start_token_id
        ids[0,start+2]=model_config.image_token_id
        ids[0,start+3]=model_config.vision_end_token_id
    for offset,token in ((1,model_config.vision_start_token_id),(2,model_config.image_token_id),
                         (3,model_config.vision_end_token_id)):
        found=(ids[0]==token).nonzero().flatten().tolist()
        if found!=[offset,first+offset] or first+offset>=physical:
            raise RuntimeError('synthetic image markers are ambiguous or outside the real prefix')
    labels=torch.zeros((1,SEQ),dtype=torch.long)
    mask=torch.zeros((1,SEQ),dtype=torch.float32)
    for start,end in ((0,first),(first,physical)):
        # Each independently shifted document masks its final position.
        mask[0,start+4:end-1]=1
        mask[0,start+5+micro:end-1:7]=0
        labels[0,start:end-1]=ids[0,start+1:end]
    labels.masked_fill_(mask==0,0)
    pixels=torch.randn((8,3*2*16*16),generator=generator,dtype=torch.float32)
    grid=torch.tensor([[1,2,2],[1,2,2]],dtype=torch.long)
    positions=torch.cat((torch.arange(first),torch.arange(physical-first),torch.arange(SEQ-physical)))
    pos=positions.reshape(1,1,SEQ).expand(3,1,SEQ).contiguous()
    answer=int(mask.sum());lengths=SequenceLengths(physical-answer,answer,2,physical)
    return TokenBatch(ids,labels,mask,pixels,grid,lengths,(first,physical-first,SEQ-physical),pos)


def _global_counts(batches,group,device):
    counts=[batch_loss_counts(x) for x in batches]
    vector=torch.tensor([sum(c.ce for c in counts),sum(c.mtp for c in counts),
                         *[sum(c.qsa[i] for c in counts) for i in range(13)]],
                        dtype=torch.int64,device=device)
    dist.all_reduce(vector,group=group)
    vals=vector.cpu().tolist()
    if vals[0]<=0 or vals[1]<=0 or len(vals)!=15 or any(n<=0 for n in vals[2:]):
        raise RuntimeError('invalid global loss denominators')
    return LossCounts(vals[0],vals[1],tuple(vals[2:]))


def _capture_rng(device):
    tracker=tensor_parallel.get_cuda_rng_tracker()
    return (torch.get_rng_state().clone(),torch.cuda.get_rng_state(device).clone(),
            {k:v.clone() for k,v in tracker.get_states().items()})


def _restore_rng(state,device):
    torch.set_rng_state(state[0]);torch.cuda.set_rng_state(state[1],device)
    tensor_parallel.get_cuda_rng_tracker().set_states({k:v.clone() for k,v in state[2].items()})


def _same_rng(a,b):
    return (torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]) and set(a[2])==set(b[2])
            and all(torch.equal(a[2][k],b[2][k]) for k in a[2]))


def _buffer_digest(module):
    """Fail closed on mutable registered buffers in this initial diagnostic."""
    result={}
    for name,value in module.named_buffers():
        raw=local(value).detach().contiguous().cpu()
        if raw.is_meta:raise RuntimeError('unexpected meta buffer: '+name)
        result[name]=(str(raw.dtype),tuple(raw.shape),hashlib.sha256(raw.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    return result


class _BackendObserver:
    """Capture native selection and observed dense child, not MFU or timing."""
    active=True
    def __init__(self):self.rows=[]
    def observe_qsa(self,indexer,selected_ids,valid_lengths,*,selection=None,**kwargs):
        row={'selection_type':type(selection).__name__,'main_attention_backend':'UNOBSERVED',
             'valid_lengths':list(valid_lengths)}
        self.rows.append(row)
        return row
    def observe_vision(self,*args):pass
    def observe_heads(self,*args):pass
    def observe(self,*args):pass


def _rng_scope_modules(wrapped):
    modules={'@fsdp_root':wrapped};layers=set();routers=dense=0
    for name,module in wrapped.named_modules():
        if not name:continue
        match=re.search(r'\.language_model\.decoder\.layers\.(\d+)$',name)
        if match:layers.add(int(match.group(1)))
        selected=(name.endswith(('.vision_model','.language_model','.mtp'))
                  or bool(re.search(r'\.decoder\.layers\.\d+(?:\.self_attention(?:\.core_attention(?:\.dense_core_attention)?|\.indexer)?|\.mlp(?:\.router)?)?$',name))
                  or isinstance(module,TopKRouter) or name.endswith(('.dense_core_attention',
                      '.flash_attention','.fused_attention','.unfused_attention')))
        if isinstance(module,TopKRouter):routers+=1
        if name.endswith('.dense_core_attention'):dense+=1
        if selected:modules[name]=module
    if (layers!=set(range(48)) or routers!=49 or dense!=13
            or not all(any(name.endswith(suffix) for name in modules)
                       for suffix in ('.vision_model','.language_model','.mtp'))):
        raise RuntimeError(f'incomplete RNG scope coverage: layers={len(layers)},routers={routers},dense={dense}')
    return modules


def _run_forward_backward(wrapped,batches,counts,pg,*,route_events,scope_modules=None):
    active=SimpleNamespace(global_counts=counts)
    observer=_BackendObserver();runtime=SimpleNamespace(update_buffer=active,flash_mfu_audit=observer)
    losses=[];local_tokens=None;rng_trace=[];scope_events=[]
    for i,batch in enumerate(batches):
        rng_trace.append({'stage':f'micro{i}:before_forward','state':_rng_fingerprint(_capture_rng(torch.cuda.current_device()))})
        no_sync=wrapped.no_sync() if i<len(batches)-1 else nullcontext()
        with no_sync:
            before=len(observer.rows)
            scope=(RNGScopeObserver(lambda:torch.cuda.get_rng_state(torch.cuda.current_device()),
                                    describe=attention_metadata).attach(scope_modules)
                   if scope_modules is not None else None)
            try:
                output,loss_fn=flash_next_forward_step(iter([batch]),wrapped,runtime=runtime)
            finally:
                if scope is not None:scope.close()
            if scope is not None:
                if not scope.events or scope.events[0]['name']!='@fsdp_root':
                    raise RuntimeError('missing FSDP root RNG observation')
                scope_events.extend({'micro':i,**event} for event in scope.events)
            if len(observer.rows)-before!=13:raise RuntimeError('expected 13 observed native QSA calls')
            rng_trace.append({'stage':f'micro{i}:after_forward','state':_rng_fingerprint(_capture_rng(torch.cuda.current_device()))})
            if not isinstance(output,FlashNextLossOutput):raise RuntimeError('invalid output contract')
            numerator,tokens,_=loss_fn(output)
            if not bool(torch.isfinite(numerator)):raise RuntimeError('nonfinite loss')
            losses.append({'ce':output.ce.detach().float().cpu(),
                           'mtp':output.mtp.detach().float().cpu(),
                           'qsa':torch.stack([x.detach().float() for x in output.qsa_sums]).cpu(),
                           'qsa_queries':tuple(output.qsa_queries),
                           'numerator':float(numerator.detach())})
            local_tokens=tokens if local_tokens is None else local_tokens+tokens
            numerator.backward()
            rng_trace.append({'stage':f'micro{i}:after_backward','state':_rng_fingerprint(_capture_rng(torch.cuda.current_device()))})
    finalize_model_grads([wrapped],num_tokens=local_tokens,pg_collection=pg)
    torch.cuda.synchronize()
    rng_trace.append({'stage':'after_finalize_model_grads','state':_rng_fingerprint(_capture_rng(torch.cuda.current_device()))})
    if local_tokens is None:raise RuntimeError('missing token count')
    return losses,observer.rows,rng_trace,scope_events


def _snap_grads(optimizer):
    result={}
    for p in optimizer.state:
        if p.grad is not None:
            g=local(p.grad)
            if g.dtype!=torch.float32:raise RuntimeError('MFSDP main gradient is not FP32')
            result[p]=g.detach().cpu().clone()
    if not result:raise RuntimeError('no optimizer-owned gradients')
    return result


def _global_gradient_coverage(grads,names,world):
    """Require all 13 indexer modules and main trainable groups globally."""
    indexers={};groups={'vision':False,'mtp':False,'ple_non_table':False,'output_head':False}
    for parameter,gradient in grads.items():
        name=names[id(parameter)]
        nonzero=bool(gradient.numel() and torch.isfinite(gradient).all() and gradient.abs().sum()>0)
        if '.indexer.' in name:
            prefix=name.split('.indexer.',1)[0]+'.indexer'
            indexers[prefix]=indexers.get(prefix,False) or nonzero
        if '.vision_model.' in name:groups['vision']|=nonzero
        if '.mtp.' in name:groups['mtp']|=nonzero
        if '.per_layer_embedding.' in name:groups['ple_non_table']|=nonzero
        if '.output_layer.' in name:groups['output_head']|=nonzero
    reports=[None]*world
    dist.all_gather_object(reports,{'indexers':indexers,'groups':groups})
    merged_indexers={}
    merged_groups={key:False for key in groups}
    for report in reports:
        for key,value in report['indexers'].items():merged_indexers[key]=merged_indexers.get(key,False) or value
        for key,value in report['groups'].items():merged_groups[key]|=value
    if len(merged_indexers)!=13 or not all(merged_indexers.values()) or not all(merged_groups.values()):
        raise RuntimeError(f'incomplete gradient coverage: indexers={merged_indexers} groups={merged_groups}')
    return {'indexers':len(merged_indexers),'groups':merged_groups}


def _restore_grads(params,grads):
    with torch.no_grad():
        for p in params:
            if p in grads:
                if p.grad is None:raise RuntimeError('parameter grad presence changed')
                local(p.grad).copy_(grads[p].to(device=local(p.grad).device))
            elif p.grad is not None:raise RuntimeError('unexpected gradient for parameter')


def _snapshot_weights(params):
    return {p:local(p).detach().cpu().clone() for p in params}


def _restore_weights(snapshot,wrapped,device):
    with torch.no_grad():
        for p,value in snapshot.items():local(p).copy_(value.to(device=local(p).device))
    sync_model_weights_from_main_weights(wrapped.module.parameters())
    torch.cuda.synchronize(device)


def main():
    if os.environ.get('FLASH_NATIVE_PACK_TINY_EXPLICIT')!='1':
        raise RuntimeError('diagnostic opt-in missing; an external exclusive GPU guard is required')
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local_rank=int(os.environ['LOCAL_RANK'])
    ep=int(os.environ.get('FLASH_NATIVE_PACK_TINY_EP','1'))
    mode=os.environ.get('FLASH_NATIVE_PACK_TINY_MODE')
    if mode not in ('baseline_aa','ab'):
        raise ValueError('explicit baseline_aa or ab diagnostic mode required')
    recompute=os.environ.get('FLASH_NATIVE_PACK_TINY_RECOMPUTE')
    prefetch=os.environ.get('FLASH_NATIVE_PACK_TINY_PREFETCH')
    scope_mode=os.environ.get('FLASH_NATIVE_PACK_TINY_RNG_SCOPE')
    if recompute not in ('0','1') or prefetch not in ('0','default') or scope_mode not in ('0','1'):
        raise ValueError('explicit recompute {0,1} and prefetch {0,default} required')
    if ep not in (1,2,8) or world!=2*ep or local_rank<0:
        raise ValueError('requires EP in {1,2,8} with EDP2 and WORLD=2*EP')
    out=Path(os.environ['FLASH_NATIVE_PACK_TINY_OUT']).resolve()
    if not out.is_relative_to(Path('/tmp').resolve()) or not out.is_dir():
        raise ValueError('output must be a pre-existing isolated local /tmp directory')
    torch.cuda.set_device(local_rank);device=torch.device('cuda',local_rank)
    torch.set_num_threads(2)
    dist.init_process_group('nccl',device_id=device)
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,
                                                 expert_model_parallel_size=ep,expert_tensor_parallel_size=1)
        # A/A and A/B are separate processes. Bind the CPU generator too so
        # their recorded starting state is comparable; CUDA trackers are then
        # explicitly reset by Megatron's native rank-aware seeding routine.
        torch.random.default_generator.manual_seed(2026+rank)
        tensor_parallel.model_parallel_cuda_manual_seed(2026)
        raw=json.loads(Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json').read_text())
        cfg=proxy_config(raw)
        cfg['text_config']['num_hidden_layers']=48
        cfg['text_config']['layer_types']=raw['text_config']['layer_types']
        cfg['text_config']['num_experts_per_tok']=10
        cfg['text_config']['max_position_embeddings']=512
        model_cfg=AutoBridge.from_hf_config(Qwen4ExpConfig.from_dict(cfg)).get_model_config()
        t=model_cfg.transformer
        for key,value in [('tensor_model_parallel_size',1),('pipeline_model_parallel_size',1),('context_parallel_size',1),
            ('expert_model_parallel_size',ep),('expert_tensor_parallel_size',1),('moe_router_load_balancing_type','none'),
            ('moe_aux_loss_coeff',0.0),('bf16',True),('params_dtype',torch.bfloat16),('perform_initialization',False),
            ('use_cpu_initialization',False),('ple_embedding_sharding','ep'),('ple_freeze_ngram_embeddings',True),
            ('moe_single_grouped_weight',False),('moe_single_grouped_bias',False),('calculate_per_token_loss',True),
            ('hidden_dropout',0.0),('attention_dropout',0.0)]:
            setattr(t,key,value)
        model_cfg.seq_length=SEQ*GA;model_cfg.init_model_with_meta_device=False
        pg=ProcessGroupCollection.use_mpu_process_groups()
        if (dist.get_world_size(pg.dp_cp)!=world or dist.get_world_size(pg.expt_dp)!=2
                or dist.get_world_size(pg.tp)!=1 or dist.get_world_size(pg.pp)!=1
                or dist.get_world_size(pg.cp)!=1 or dist.get_world_size(pg.ep)!=ep
                or dist.get_world_size(pg.expt_tp)!=1):
            raise RuntimeError('actual DP/EP/EDP/TP/PP/CP groups differ from the requested layout')
        with world_engram_cpu_initialization():model=build_flash_next_vl_model(model_cfg,pg)
        model.train()
        vision_cfg=model.vision_model.config
        randomness_config={'language_hidden_dropout':t.hidden_dropout,'language_attention_dropout':t.attention_dropout,
            'vision_hidden_dropout':vision_cfg.hidden_dropout,'vision_attention_dropout':vision_cfg.attention_dropout,
            'moe_input_jitter_eps':t.moe_input_jitter_eps,
            'moe_router_force_load_balancing':t.moe_router_force_load_balancing,
            'moe_router_force_biased':t.moe_router_force_biased}
        if randomness_config!={'language_hidden_dropout':0.0,'language_attention_dropout':0.0,
                'vision_hidden_dropout':0.0,'vision_attention_dropout':0.0,
                'moe_input_jitter_eps':None,'moe_router_force_load_balancing':False,'moe_router_force_biased':None}:
            raise RuntimeError(f'unexpected dropout or random router configuration: {randomness_config}')
        emb,=tuple(m for m in model.modules() if isinstance(m,FrozenEPNgramEmbedding))
        with torch.no_grad():
            for name,p in model.named_parameters():
                if p.is_meta or not p.is_floating_point():raise RuntimeError('invalid parameter '+name)
                ident=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
                owner_rank=rank if p is emb.weight else 0
                generator=torch.Generator(device=p.device).manual_seed((2026+ident+100003*owner_rank)%(2**63-1))
                p.normal_(mean=0.0,std=0.02,generator=generator)
        enable_flash_next_full_sft([model],expected_indexers=13,freeze_engram=True)
        if recompute=='1':enable_flash_next_recompute([model])
        prepare_flash_next_fsdp_model([model],init=None,expected_world_size=world,
                                     expected_frozen_engram=True,require_verified_import=False,
                                     dedicated_frozen_lookup_group=True)
        model.cuda(device)
        if emb._frozen_host_engram_owner.checkpoint_weight.device.type!='cpu' or emb.weight.requires_grad:
            raise RuntimeError('frozen CPU table contract failed')
        float16=Float16Module(t,model)
        ddp=DistributedDataParallelConfig(use_megatron_fsdp=True,megatron_fsdp_version=2,
            data_parallel_sharding_strategy='optim_grads_params',expert_data_parallel_sharding_strategy='optim_grads_params',
            megatron_fsdp_main_params_dtype=torch.bfloat16,megatron_fsdp_main_grads_dtype=torch.float32,
            grad_reduce_in_fp32=True,overlap_grad_reduce=False,average_in_collective=False,
            suggested_communication_unit_size=0 if prefetch=='0' else None)
        wrapped=FullyShardedDataParallelV2(t,ddp,float16,device=device,pg_collection=pg)
        params=[p for p in wrapped.parameters() if p.requires_grad]
        opt_cfg=OptimizerConfig(optimizer='adam',lr=.001,weight_decay=0.,adam_beta1=.9,adam_beta2=.95,
                                adam_eps=1e-8,bf16=True,clip_grad=1.0,use_precision_aware_optimizer=True)
        def guarded():
            factory=partial(BucketedCPUShardAdamW,bucket_bytes=8<<20,pageable_master=False,synchronize_preflight=True)
            cls=make_cpu_fsdp_optimizer(FullyShardedOptimizer,owner_key='cpu_adamw_owners',
                                       load_owner_key='cpu_adamw_owners',optimizer_factory=factory,
                                       enforce_global_finite=True)
            temporary=torch.optim.AdamW(params,lr=.001,weight_decay=0.,betas=(.9,.95),eps=1e-8)
            result=cls(temporary,opt_cfg,None,None,model_chunks=[wrapped])
            result.grad_stats_parallel_group=dist.group.WORLD
            result.optimizer.initialize()
            return result
        reference,candidate=guarded(),guarded()
        ref_opt,candidate_opt=reference.optimizer,candidate.optimizer
        if set(ref_opt.state)!=set(candidate_opt.state):raise RuntimeError('optimizer ownership differs')
        names={id(p):name for name,p in wrapped.named_parameters()}
        if any(id(p) not in names for p in ref_opt.state):raise RuntimeError('missing semantic parameter name')
        routers={name:m for name,m in wrapped.named_modules() if isinstance(m,TopKRouter)}
        if len(routers)!=49:raise RuntimeError(f'expected 49 real top10 routers, got {len(routers)}')
        scope_modules=_rng_scope_modules(wrapped) if scope_mode=='1' else None
        scope_types=({name:type(module).__module__+'.'+type(module).__qualname__
                      for name,module in scope_modules.items()} if scope_modules is not None else {})
        captures={};handles=[]
        for name,router in routers.items():
            def hook(_module,_args,result,name=name):
                # Ignore activation checkpoint replay and observe initial forward only.
                if torch._C._current_graph_task_id()!=-1:return
                if not isinstance(result,tuple) or len(result)!=2:raise RuntimeError('unexpected router output')
                route=result[1]
                if not isinstance(route,torch.Tensor) or route.ndim!=2 or route.dtype!=torch.bool:
                    raise RuntimeError('router map must be a 2D boolean tensor')
                if not bool((route.sum(dim=1)==10).all()):raise RuntimeError('non-top10 or dropped token')
                captures.setdefault(name,[]).append(route.detach().cpu())
            handles.append(router.register_forward_hook(hook))
        batches=[_make_batch(rank,i,model.model_config) for i in range(GA)]
        packed,sources=pack_group(batches,target_length=SEQ*GA,pad_token_id=0)
        # Prepare only the observed nonpersistent vision RoPE cache with the
        # exact method used by forward, using every reference image grid.
        vision=model.vision_model
        if type(vision.rotary_pos_emb) is not Qwen3VLVisionRotaryEmbedding:
            raise RuntimeError('unexpected vision rotary implementation')
        warm_before=_buffer_digest(wrapped);warm_rng=_capture_rng(device);warm_weights=_parameter_fingerprint(wrapped)
        warm_grid=torch.cat([x.image_grid_thw for x in batches]).to(device)
        if not torch.equal(warm_grid.cpu(),packed.image_grid_thw):
            raise RuntimeError('reference and packed image grids differ')
        rotary_init=warm_vision_rotary(vision,warm_grid)
        rotary_init['inv_freq_sha256']=_digest_tensor(rotary_init.pop('inv_freq'))
        warm_after=_buffer_digest(wrapped);warm_changes=buffer_changes(warm_before,warm_after)
        expected_name='module.module.vision_model.rotary_pos_emb.inv_freq'
        if (len(warm_changes)!=1 or warm_changes[0]['name']!=expected_name
                or warm_changes[0]['stages'][0] is not None
                or warm_changes[0]['stages'][1]!=('torch.float32',(4,),rotary_init['inv_freq_sha256'])
                or not _same_rng(warm_rng,_capture_rng(device))
                or warm_weights!=_parameter_fingerprint(wrapped)):
            raise RuntimeError('rotary initialization changed other buffers, RNG or weights')
        rotary_init['buffer_name']=expected_name
        sample_identity=_sample_fingerprint(batches)
        counts=_global_counts(batches,pg.dp_cp,device)
        table_before=hashlib.sha256(emb.weight.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        weights_a=_snapshot_weights(ref_opt.state)
        weights_b={p:value.clone() for p,value in weights_a.items()}
        initial_weight_fingerprint=_weights_fingerprint(weights_a,names)
        initial_rng_fingerprint=None
        reports=[]
        for step in range(1,3):
            _restore_weights(weights_a,wrapped,device)
            rng=_capture_rng(device)
            if step==1:initial_rng_fingerprint=_rng_fingerprint(rng)
            buffers_before=_buffer_digest(wrapped)
            reference.zero_grad(set_to_none=True);captures.clear()
            # Observer control: A/A reference is uninstrumented and its candidate
            # is instrumented; A/B instruments both paths only after A/A passes.
            a_losses,a_backend,a_rng_trace,a_scope=_run_forward_backward(wrapped,batches,counts,pg,route_events=captures,
                scope_modules=scope_modules if mode=='ab' else None)
            a_routes={k:list(v) for k,v in captures.items()}
            grad_a=_snap_grads(ref_opt)
            rng_a=_capture_rng(device)
            buffers_a=_buffer_digest(wrapped)
            candidate.zero_grad(set_to_none=True);captures.clear()
            _restore_weights(weights_b,wrapped,device);_restore_rng(rng,device)
            buffers_before_b=_buffer_digest(wrapped)
            b_losses,b_backend,b_rng_trace,b_scope=_run_forward_backward(wrapped,[packed] if mode=='ab' else batches,counts,pg,route_events=captures,scope_modules=scope_modules)
            b_routes={k:list(v) for k,v in captures.items()}
            grad_b=_snap_grads(candidate_opt)
            rng_b=_capture_rng(device)
            buffers_b=_buffer_digest(wrapped)
            coverage_a=_global_gradient_coverage(grad_a,names,world)
            coverage_b=_global_gradient_coverage(grad_b,names,world)
            failures=[]
            if not _same_rng(rng_a,rng_b):failures.append({'name':'rng_state_after_backward'})
            if buffers_before!=buffers_a or buffers_before!=buffers_b:
                failures.append({'name':'registered_buffer_mutated',
                    'stages':['before_reference','after_reference','before_candidate','after_candidate'],
                    'changes':buffer_changes(buffers_before,buffers_a,buffers_before_b,buffers_b)})
            if set(grad_a)!=set(grad_b):failures.append({'name':'gradient_presence'})
            for p in grad_a.keys()&grad_b.keys():
                if item:=compare_tensor('grad:'+names[id(p)],grad_a[p],grad_b[p],rtol=GRAD_REL):failures.append(item)
            # Compare CE/MTP only at real source positions; padding placement changes.
            for index,(a,source) in enumerate(zip(a_losses,sources,strict=True)):
                for field in ('ce','mtp'):
                    other=(b_losses[0][field][0,source.target_start:source.target_end]
                           if mode=='ab' else b_losses[index][field][0,:source.source_physical])
                    if item:=compare_tensor(f'{field}:{index}',a[field][0,:source.source_physical],
                        other,rtol=LOSS_RTOL,
                        absolute_limit=LOSS_ATOL):failures.append(item)
            for q in range(13):
                a=sum(row['qsa'][q] for row in a_losses)
                b=sum(row['qsa'][q] for row in b_losses)
                if item:=compare_tensor(f'qsa:{q}',a,b,rtol=LOSS_RTOL,
                                        absolute_limit=LOSS_ATOL):failures.append(item)
                if sum(row['qsa_queries'][q] for row in a_losses)!=sum(row['qsa_queries'][q] for row in b_losses):
                    failures.append({'name':f'qsa_count:{q}'})
            if set(a_routes)!=set(routers) or set(b_routes)!=set(routers):failures.append({'name':'router_coverage'})
            for name in set(a_routes)&set(b_routes):
                expected_b=1 if mode=='ab' else GA
                if len(a_routes[name])!=GA or len(b_routes[name])!=expected_b:
                    failures.append({'name':'router_calls:'+name});continue
                if mode=='ab':
                    failures.extend(compare_valid_routes(name,a_routes[name],b_routes[name][0],sources))
                else:
                    for index,source in enumerate(sources):
                        if not torch.equal(a_routes[name][index][:source.source_physical],
                                           b_routes[name][index][:source.source_physical]):
                            failures.append({'name':f'router_exact:{name}:{index}'})
            targets=[p for p in ref_opt.state if any(f'.decoder.layers.{i}.self_attention.A_log' in names[id(p)]
                                                       for i in (0,17,42))]
            target_initial={p:{'weight_a':small_tensor_record(weights_a[p]),'weight_b':small_tensor_record(weights_b[p]),
                               'master_a':small_tensor_record(ref_opt.state[p]['master_param']),
                               'master_b':small_tensor_record(candidate_opt.state[p]['master_param']),
                               'gradient_a':small_tensor_record(grad_a[p]) if p in grad_a else None,
                               'gradient_b':small_tensor_record(grad_b[p]) if p in grad_b else None}
                            for p in targets}
            _restore_weights(weights_a,wrapped,device);_restore_grads(ref_opt.state,grad_a)
            first=reference.step();torch.cuda.synchronize()
            if not first[0]:raise RuntimeError('reference optimizer skipped')
            clipped_a=_snap_grads(ref_opt)
            ref_weights=_snapshot_weights(ref_opt.state)
            _restore_weights(weights_b,wrapped,device);_restore_grads(candidate_opt.state,grad_b)
            second=candidate.step();torch.cuda.synchronize()
            if not second[0]:raise RuntimeError('candidate optimizer skipped')
            clipped_b=_snap_grads(candidate_opt)
            weights_a=ref_weights
            weights_b=_snapshot_weights(candidate_opt.state)
            target_diagnostics=[]
            for p in targets:
                target_diagnostics.append({'name':names[id(p)],'before_update':target_initial[p],
                    'clipped_gradient_a':small_tensor_record(clipped_a[p]) if p in clipped_a else None,
                    'clipped_gradient_b':small_tensor_record(clipped_b[p]) if p in clipped_b else None,
                    'weight_a':small_tensor_record(ref_weights[p]),'weight_b':small_tensor_record(local(p)),
                    'master_a':small_tensor_record(ref_opt.state[p]['master_param']),
                    'master_b':small_tensor_record(candidate_opt.state[p]['master_param']),
                    'm_a':small_tensor_record(ref_opt.state[p]['exp_avg']),
                    'm_b':small_tensor_record(candidate_opt.state[p]['exp_avg']),
                    'v_a':small_tensor_record(ref_opt.state[p]['exp_avg_sq']),
                    'v_b':small_tensor_record(candidate_opt.state[p]['exp_avg_sq']),
                    'gradient_difference':small_tensor_difference(grad_a[p],grad_b[p]) if p in grad_a and p in grad_b else None,
                    'weight_difference':small_tensor_difference(ref_weights[p],local(p)),
                    'master_difference':small_tensor_difference(ref_opt.state[p]['master_param'],candidate_opt.state[p]['master_param'])})
            if item:=compare_tensor('grad_norm',torch.as_tensor(first[1]),torch.as_tensor(second[1]),
                                    rtol=GRAD_REL):failures.append(item)
            if set(clipped_a)!=set(clipped_b):failures.append({'name':'clipped_gradient_presence'})
            for p in clipped_a.keys()&clipped_b.keys():
                if item:=compare_tensor('clipped_grad:'+names[id(p)],clipped_a[p],clipped_b[p],rtol=GRAD_REL):failures.append(item)
            for p in ref_opt.state:
                name=names[id(p)]
                if item:=compare_tensor('weight:'+name,ref_weights[p],local(p),rtol=WEIGHT_REL,
                                        absolute_limit=WEIGHT_MAX):failures.append(item)
                for key,rel in (('master_param',WEIGHT_REL),('exp_avg',M_REL),('exp_avg_sq',V_REL)):
                    if item:=compare_tensor(key+':'+name,ref_opt.state[p][key],candidate_opt.state[p][key],rtol=rel,
                                            absolute_limit=WEIGHT_MAX if key=='master_param' else None):failures.append(item)
                if not torch.equal(ref_opt.state[p]['step'],candidate_opt.state[p]['step']):
                    failures.append({'name':'adam_step:'+name})
            table_after=hashlib.sha256(emb.weight.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            if table_before!=table_after or emb.weight.grad is not None:failures.append({'name':'frozen_table'})
            status=[None]*world
            dist.all_gather_object(status,{'rank':rank,'failures':failures})
            report={'rank':rank,'world':world,'ep':ep,'edp':2,'mode':mode,'step':step,'recompute':recompute,'prefetch':prefetch,'failure_count':len(failures),
                    'rng_scope_mode':scope_mode,'rng_scope_reference':a_scope,'rng_scope_candidate':b_scope,
                    'rng_scope_module_types':scope_types,'randomness_config':randomness_config,
                    'failures':failures,'router_count':len(routers),'qsa_count':13,'source_count':GA,
                    'gradient_coverage_reference':coverage_a,'gradient_coverage_packed':coverage_b,
                    'source_identity':sample_identity,'initial_weights_sha256':initial_weight_fingerprint,
                    'vision_rotary_init':rotary_init,
                    'initial_rng_sha256':initial_rng_fingerprint,'frozen_table_sha256':table_before,
                    'checked_parameters':len(ref_opt.state),'checked_gradient_shards':len(grad_a),
                    'global_counts':{'ce':counts.ce,'mtp':counts.mtp,'qsa':counts.qsa},
                    'physical_geometry':{'baseline_slots':sum(x.input_ids.numel() for x in batches),
                         'packed_slots':packed.input_ids.numel(),'real_tokens':packed.lengths.physical,
                         'baseline_max_segments':[max(x.segment_lengths) for x in batches],
                         'packed_max_segment':max(packed.segment_lengths),
                         'packed_padding_segments':list(packed.segment_lengths[len([n for x in sources for n in x.segments]):])},
                    'qsa_backend_reference':a_backend,'qsa_backend_candidate':b_backend,
                    'rng_trace_reference':a_rng_trace,'rng_trace_candidate':b_rng_trace,
                    'rng_after_backward_difference':rng_fingerprint_changes(_rng_fingerprint(rng_a),_rng_fingerprint(rng_b)),
                    'a_log_diagnostics':target_diagnostics,
                    'max_allocated':torch.cuda.max_memory_allocated(),'max_reserved':torch.cuda.max_memory_reserved(),
                    'limits':{'grad_rel':GRAD_REL,'weight_rel':WEIGHT_REL,'weight_max':WEIGHT_MAX,
                              'm_rel':M_REL,'v_rel':V_REL,'loss_rtol':LOSS_RTOL,'loss_atol':LOSS_ATOL,
                              'route_exact':ROUTE_REQUIRES_EXACT},
                    'scope':'synthetic tiny BF16 MFSDP; QSA may fall back dense; no real 180B or MFU'}
            (out/f'rank-{rank:05d}-step-{step}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            if any(row['failures'] for row in status):raise RuntimeError('packed comparison failed on at least one rank')
            sync_model_weights_from_main_weights(wrapped.module.parameters());torch.cuda.synchronize()
        for handle in handles:handle.remove()
        dist.barrier();parallel_state.destroy_model_parallel()
    finally:dist.destroy_process_group()


if __name__=='__main__':main()
