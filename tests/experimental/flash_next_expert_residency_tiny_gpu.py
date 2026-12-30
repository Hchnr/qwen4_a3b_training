"""Two-GPU EP1/DP2 BF16 FSDP-v2 expert-residency numerical diagnostic.

Diagnostic: random tiny weights/images, two GA4 updates, no checkpoint,
no full-size model, no sixteen-rank topology and no production recipe path.
This test calls ResidencyController directly; it cannot validate the WORLD16
production-installation preflight or serve as a throughput measurement.
"""
import json
import os
from types import SimpleNamespace
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from transformers import Qwen4ExpConfig
from megatron.bridge import AutoBridge
from megatron.bridge.models.qwen.qwen4_moe.validation.proxy import proxy_config
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import PerLayerEmbedding
from megatron.core import parallel_state, tensor_parallel
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2, sync_model_weights_from_main_weights
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from qwen_sft.megatron.flash_next.host_init import world_engram_cpu_initialization
from qwen_sft.megatron.flash_next.trainability import enable_flash_next_full_sft
from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
from qwen_sft.megatron.flash_next.forward_step import flash_next_forward_step
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
from megatron.core.transformer.module import Float16Module
import hashlib
import time
from qwen_sft.megatron.flash_next.builder import build_flash_next_vl_model
from qwen_sft.megatron.fsdp_optimizer import make_cpu_fsdp_optimizer
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedOptimizer
from functools import partial
from qwen_sft.megatron.host_engram import enable_host_engram
from qwen_sft.megatron.host_engram_optimizer import HostEngramOptimizer
from qwen_sft.megatron.packing import action58_packed_seq_params

rank=int(os.environ['RANK']); local_rank=int(os.environ['LOCAL_RANK']); out=Path(os.environ['FLASH_TINY_RUN'])
assert int(os.environ['WORLD_SIZE'])==2 and local_rank in (0,1)
torch.cuda.set_device(local_rank); device=torch.device('cuda', local_rank)
torch.set_num_threads(4)
dist.init_process_group('nccl',device_id=device)
parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,
                                         expert_model_parallel_size=1,expert_tensor_parallel_size=1)
import random, numpy as np
random.seed(2026);np.random.seed(2026);torch.manual_seed(2026)
tensor_parallel.model_parallel_cuda_manual_seed(2026)
raw=json.loads(Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json').read_text())
cfg=proxy_config(raw)
cfg['text_config']['num_hidden_layers']=48
cfg['text_config']['layer_types']=raw['text_config']['layer_types']
cfg['text_config']['num_experts_per_tok']=10
cfg['text_config']['max_position_embeddings']=128
model_cfg=AutoBridge.from_hf_config(Qwen4ExpConfig.from_dict(cfg)).get_model_config()
t=model_cfg.transformer
for k,v in [('tensor_model_parallel_size',1),('pipeline_model_parallel_size',1),('context_parallel_size',1),
            ('expert_model_parallel_size',1),('expert_tensor_parallel_size',1),('moe_router_load_balancing_type','none'),
            ('moe_aux_loss_coeff',0.0),('bf16',True),('params_dtype',torch.bfloat16),('perform_initialization',False),
            ('use_cpu_initialization',False),('ple_embedding_sharding','ep'),('ple_freeze_ngram_embeddings',True),
            ('moe_single_grouped_weight',False),('moe_single_grouped_bias',False),('calculate_per_token_loss',True)]:
    setattr(t,k,v)
model_cfg.seq_length=96; model_cfg.init_model_with_meta_device=False
pg=ProcessGroupCollection.use_mpu_process_groups()
torch.cuda.reset_peak_memory_stats()
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
def all_rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'cpu':torch.get_rng_state().cpu().clone(),
            'cuda':torch.cuda.get_rng_state(device).cpu().clone(),
            'tracker':{k:v.cpu().clone() for k,v in get_cuda_rng_tracker().get_states().items()}}
initial_rng=all_rng()
print(f'rank={rank} BUILD start',flush=True)
with world_engram_cpu_initialization():
    model=build_flash_next_vl_model(model_cfg,pg)
model.train()
model_build_order=[(n,tuple(p.shape),str(p.dtype)) for n,p in model.named_parameters()]
emb,=tuple(m for m in model.modules() if isinstance(m,FrozenEPNgramEmbedding))
with torch.no_grad():
    for name,p in model.named_parameters():
        if p.is_meta or not p.is_floating_point(): raise RuntimeError(f'invalid parameter {name}')
        ident=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
        owner_rank=rank if p is emb.weight else 0
        gen=torch.Generator(device=p.device).manual_seed((2026+ident+100003*owner_rank)%(2**63-1))
        p.normal_(mean=0.0,std=0.02,generator=gen)
enable_flash_next_full_sft([model],expected_indexers=13,freeze_engram=True)
from qwen_sft.megatron.flash_next.recompute import enable_flash_next_recompute
enable_flash_next_recompute([model])
expected=tuple(i for i in range(48) if i!=1)
if model.language_model.flash_checkpoint_indices!=expected:raise RuntimeError('recompute selection differs')
prepare_flash_next_fsdp_model([model],init=None,expected_world_size=2,expected_frozen_engram=True,
                              require_verified_import=False,dedicated_frozen_lookup_group=True)
model.cuda(device)
owner=emb._frozen_host_engram_owner
if owner.checkpoint_weight.device.type!='cpu' or emb.weight.requires_grad: raise RuntimeError('frozen CPU owner invalid')
# Match native production order exactly: Float16Module is inside MFSDP v2.
float16=Float16Module(t,model)
ddp=DistributedDataParallelConfig(use_megatron_fsdp=True,megatron_fsdp_version=2,
    data_parallel_sharding_strategy='optim_grads_params',expert_data_parallel_sharding_strategy='optim_grads_params',
    megatron_fsdp_main_params_dtype=torch.bfloat16,megatron_fsdp_main_grads_dtype=torch.float32,
    overlap_grad_reduce=False,average_in_collective=False)
wrapped=FullyShardedDataParallelV2(t,ddp,float16,device=device,pg_collection=pg)
params=[p for p in wrapped.parameters() if p.requires_grad]
def optimizer_progress(event):
    import time
    try:host=dict(torch.cuda.memory.host_memory_stats())
    except Exception as exc:host={'error':str(exc)}
    with (out/f'optimizer-progress-rank{rank}.jsonl').open('a') as stream:
        stream.write(json.dumps({'rank':rank,'wall_time_ns':time.time_ns(),'event':event,'host_memory_stats':host})+'\n')
opt_cfg=OptimizerConfig(optimizer='adam',lr=0.001,weight_decay=0.0,adam_beta1=0.9,adam_beta2=0.95,
                        adam_eps=1e-8,bf16=True,clip_grad=1.0,use_precision_aware_optimizer=True)
factory=partial(BucketedCPUShardAdamW,bucket_bytes=8<<20,pageable_master=False,
                synchronize_preflight=True,progress=optimizer_progress,progress_bytes=1<<20)
guarded_cls=make_cpu_fsdp_optimizer(FullyShardedOptimizer,owner_key='cpu_adamw_owners',
                                   load_owner_key='cpu_adamw_owners',optimizer_factory=factory,
                                   enforce_global_finite=True)
temporary=torch.optim.AdamW(params,lr=0.001,weight_decay=0.0,betas=(0.9,0.95),eps=1e-8)
guarded_optimizer=guarded_cls(temporary,opt_cfg,None,None,model_chunks=[wrapped])
# Match the pinned Megatron optimizer factory's MFSDP v2 setup.
guarded_optimizer.grad_stats_parallel_group=dist.group.WORLD
opt=guarded_optimizer.optimizer
opt.initialize()

# Restricted real-model experiment: native full recompute, no checkpoint.
from contextlib import nullcontext
from qwen_sft.megatron.flash_next.update_batch import LossCounts
from qwen_sft.megatron.flash_next.expert_residency import ResidencyController, _verify_pinned_lifecycle
mode=os.environ['FLASH_RESIDENCY_MODE']
prefetch=os.environ['FLASH_RESIDENCY_PREFETCH']
if mode not in ('observe','hold') or prefetch not in ('zero','recorded'):
    raise RuntimeError('expected observe/hold and zero/recorded prefetch')
_verify_pinned_lifecycle()
unit=model.language_model.decoder.layers[0].mlp.experts
from dataclasses import replace
if prefetch=='zero':
    for fsdp_unit in tuple(unit.context._module_names):
        fsdp_unit._schedule_policy=replace(fsdp_unit._schedule_policy,forward_prefetch_size=0,backward_prefetch_size=0)
else:
    if (unit.context.prefetch_order.name!='RECORDED'
            or any(fsdp_unit._schedule_policy.forward_prefetch_size is not None
                   or fsdp_unit._schedule_policy.backward_prefetch_size is not None
                   for fsdp_unit in unit.context._module_names)):
        raise RuntimeError('expected pinned default RECORDED one-successor prefetch')
if not unit.name.endswith('.language_model.decoder.layers.0.mlp.experts'):
    raise RuntimeError(f'wrong selected expert unit: {unit.name}')
if len(unit._parameter_groups)!=1: raise RuntimeError('one selected group required')
group=unit._parameter_groups[0]
if group.mesh.mesh.tolist()!=[0,1] or group.dtype!=torch.bfloat16 or group._model_weight_is_stale:
    raise RuntimeError('tiny selected group must be fresh BF16 DP2')
reductions=[]
original_reduce=unit._reduce_gradient_groups
def counted_reduce(m,*args,**kwargs):
    reductions.append(1); return original_reduce(*args,**kwargs)
unit._reduce_gradient_groups=MethodType(counted_reduce,unit)
guard=ResidencyController(unit,unit.context,guarded_optimizer,mode=mode,layer=0,rank=rank,out=out).install()
lifecycle_pending=[]
def lifecycle_snapshot(label):
    stream=torch.cuda.current_stream(device)
    event=torch.cuda.Event();event.record(stream)
    owner=group._owning_module()
    def binding(full):
        return all(owner.get_parameter(fqn) is (p.unsharded if full else p.sharded)
                   for p in group.fsdp_parameters for fqn in p.fqns)
    lifecycle_pending.append(({'label':label,'host_monotonic_ns':time.monotonic_ns(),
        'phase':unit.phase.name,'stream':int(stream.cuda_stream),
        'allgather_stream':int(unit.context.allgather_stream.cuda_stream),
        'unshard_events':sorted(getattr(k,'name',str(k)) for k in group._unshard_events),
        'storage_allocated':group._unsharded_model_weight.is_allocated,
        'full_binding':binding(True),'shard_binding':binding(False)},event))
old_unshard=group.unshard_parameters
def tracked_unshard(*args,**kwargs):
    lifecycle_snapshot('unshard_enter')
    try:return old_unshard(*args,**kwargs)
    finally:lifecycle_snapshot('unshard_exit')
group.unshard_parameters=tracked_unshard
old_reshard=unit.reshard
def tracked_reshard(_unit):
    lifecycle_snapshot('reshard_enter')
    try:return old_reshard()
    finally:lifecycle_snapshot('reshard_exit')
unit.reshard=MethodType(tracked_reshard,unit)
unit.register_forward_pre_hook(lambda *_args:lifecycle_snapshot('forward_pre'),prepend=False)
unit.register_forward_hook(lambda *_args:lifecycle_snapshot('forward_post'),prepend=False)
unit.register_full_backward_pre_hook(lambda *_args:lifecycle_snapshot('backward_pre'),prepend=False)
T=96; ga=4
batches=[]
for mb in range(ga):
    gen=torch.Generator(device='cpu').manual_seed(7001+rank*100+mb)
    real=(96,80,72,88)[(mb+rank)%4]
    ids=torch.randint(20,120,(1,T),generator=gen)
    ids[0,1]=model.model_config.vision_start_token_id;ids[0,2]=model.model_config.image_token_id
    ids[0,3]=model.model_config.vision_end_token_id
    labels=torch.randint(20,120,(1,T),generator=gen)
    mask=torch.zeros((1,T),dtype=torch.float32);mask[0,4:real]=1
    pixels=torch.randn((4,3*2*16*16),generator=gen,dtype=torch.float32)
    grid=torch.tensor([[1,2,2]],dtype=torch.long)
    pos=torch.arange(T).reshape(1,1,T).expand(3,1,T).contiguous()
    segments=(real,) if real==T else (real,T-real)
    batches.append(SimpleNamespace(input_ids=ids,labels=labels,loss_mask=mask,
        lengths=SimpleNamespace(physical=real),segment_lengths=segments,position_ids=pos,
        pixel_values=pixels,image_grid_thw=grid))
local_counts=[batch_loss_counts(batch) for batch in batches]
local_vector=[sum(c.ce for c in local_counts),sum(c.mtp for c in local_counts)]
local_vector += [sum(c.qsa[i] for c in local_counts) for i in range(13)]
global_vector=torch.tensor(local_vector,dtype=torch.int64,device=device)
dist.all_reduce(global_vector)
counts=global_vector.cpu().tolist()
if min(counts)<=0: raise RuntimeError('test requires positive supervision and indexer counts')
global_counts=LossCounts(counts[0],counts[1],tuple(counts[2:]))
def local(x): return x.to_local() if isinstance(x,DTensor) else x
def digest(t):
    v=local(t.detach()).contiguous().cpu()
    return {'shape':list(v.shape),'dtype':str(v.dtype),
            'sha256':hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
def finite(t): return bool(torch.isfinite(local(t.detach())).all().item())
def cpu_copy(t): return local(t.detach()).contiguous().to(device='cpu',copy=True)
input_identity=[{'input_ids':digest(b.input_ids),'labels':digest(b.labels),
                 'loss_mask':digest(b.loss_mask),'pixels':digest(b.pixel_values),
                 'image_grid':digest(b.image_grid_thw),'segments':list(b.segment_lengths)} for b in batches]
frozen_before=digest(owner.checkpoint_weight)
router_hash=[];router_pending=[]
def make_router_observer(name):
    def observe_router(_module,_args,result):
        # Clone on-device without blocking the host at every router. This still
        # perturbs the schedule and is not a performance measurement.
        router_pending.append((name,result[1].detach().clone()))
    return observe_router
for idx,layer in enumerate(model.language_model.decoder.layers):
    layer.mlp.router.register_forward_hook(make_router_observer(f'trunk.{idx}'))
model.mtp.decoder.layers[0].mlp.router.register_forward_hook(make_router_observer('mtp.0'))
model_names={p:n for n,p in wrapped.named_parameters() if p in opt.state}
if set(model_names)!=set(opt.state): raise RuntimeError('optimizer ownership missing')
history=[]
for step in range(2):
    opt.zero_grad(set_to_none=True)
    before_reduce=len(reductions);loss_tensors=[];output_tensors=[];token_tensors=[];local_ce=0
    for mb,batch in enumerate(batches):
        with (wrapped.no_sync() if mb+1<ga else nullcontext()):
            output,loss_fn=flash_next_forward_step(iter([batch]),wrapped,update_buffer=SimpleNamespace(global_counts=global_counts))
            if not isinstance(output,FlashNextLossOutput) or len(output.qsa_sums)!=13:raise RuntimeError('missing model output')
            numerator,tokens,_=loss_fn(output)
            loss_tensors.append(numerator.detach().clone())
            output_tensors.append(tuple(value.detach().clone() for value in output[:15]))
            token_tensors.append(tokens.detach().clone())
            local_ce+=local_counts[mb].ce;numerator.backward()
    divisor=torch.tensor(local_ce,dtype=torch.int64,device=device)
    finalize_model_grads([wrapped],num_tokens=divisor,pg_collection=pg)
    torch.cuda.synchronize()
    lifecycle_trace=[]
    for row,event in lifecycle_pending:
        row['event_complete_after_sync']=bool(event.query());lifecycle_trace.append(row)
    lifecycle_pending.clear()
    if int(divisor.item())!=counts[0]:raise RuntimeError('global token mismatch')
    if [int(x.item()) for x in token_tensors]!=[c.ce for c in local_counts]:
        raise RuntimeError('per-microbatch token mismatch')
    if any(not finite(t) for t in loss_tensors):raise RuntimeError('nonfinite loss')
    losses=[digest(t) for t in loss_tensors]
    component_digests=[[digest(t) for t in component] for component in output_tensors]
    router_hash.extend({'layer':name,'digest':digest(value)} for name,value in router_pending)
    router_pending.clear()
    raw_grads={name:(None if p.grad is None else cpu_copy(p.grad)) for p,name in model_names.items()}
    grads={name:(None if value is None else digest(value)) for name,value in raw_grads.items()}
    if any(p.grad is not None and not finite(p.grad) for p in model_names):raise RuntimeError('nonfinite gradients')
    step_result=guarded_optimizer.step()
    if not step_result[0]:raise RuntimeError('optimizer skipped')
    sync_model_weights_from_main_weights(wrapped.module.parameters())
    torch.cuda.synchronize()
    record=json.loads((out/'expert_residency'/f'rank_{rank:05d}.jsonl').read_text().splitlines()[-1])
    if (record['step']!=step+1 or record['mode']!=mode or record.get('backward_reshards')!=ga
            or not record['clean_before_optimizer']):
        raise RuntimeError('residency step audit mismatch')
    raw_state={name:{key:cpu_copy(opt.state[p][key]) for key in ('master_param','exp_avg','exp_avg_sq','step')}
               for p,name in model_names.items()}
    state={name:{key:digest(value) for key,value in values.items()} for name,values in raw_state.items()}
    if any(not finite(opt.state[p][key]) for p in model_names
           for key in ('master_param','exp_avg','exp_avg_sq','step')):
        raise RuntimeError('nonfinite optimizer state')
    raw_weights={name:cpu_copy(p) for p,name in model_names.items()}
    weights={name:digest(value) for name,value in raw_weights.items()}
    if any(not finite(p) for p in model_names):raise RuntimeError('nonfinite updated weight')
    history.append({'losses':losses,'component_digests':component_digests,'grads':grads,'weights':weights,'optimizer':state,
                    'lifecycle_trace':lifecycle_trace,
                    'selected_gathers':record['group_allgather_calls'],
                    'selected_reduces':len(reductions)-before_reduce})
    # Synthetic tiny data only; persist values for diagnostic error magnitudes.
    # Exclusive creation and per-step writes avoid silently combining attempts.
    with (out/f'raw-rank{rank}-step{step+1}.pt').open('xb') as stream:
        torch.save({'grads':raw_grads,'weights':raw_weights,'optimizer':raw_state},stream)
        stream.flush();os.fsync(stream.fileno())
    print(f'completed diagnostic update={step+1} mode={mode}',flush=True)
guard.undo()
result={'mode':mode,'rank':rank,'history':history,'router_hash':router_hash,
        'prefetch':prefetch,'input_identity':input_identity,
        'frozen_before':frozen_before,'frozen_after':digest(owner.checkpoint_weight),
        'scope':'tiny EP1/DP2 48-layer GA4, no CUDA graph, model RNG fixed, no checkpoint; not performance'}
(out/f'expert-retention-rank-{rank}.json').write_text(json.dumps(result,sort_keys=True)+'\n')
dist.barrier()
parallel_state.destroy_model_parallel()
dist.destroy_process_group()
