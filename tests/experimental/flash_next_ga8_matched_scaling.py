"""Two GPU EP1/DP2 Megatron FSDP-v2 Flash-Next proxy, one CPU AdamW update.

Diagnostic: random tiny weights/images, no checkpoint, no replay, no full-size
model, no sixteen-rank topology and no production recipe path. Gradients are
compared before clipping; the subsequent optimizer steps use clip_grad=1.0.

This exploratory reference differs from the original GA8 probe: it evaluates
the independently constructed normalized loss, scales it by the global CE
count before backward, and applies the same native late denominator to both
paths. This tests independent objective/masks under approximately matched
BF16 backward scaling; it does not prove equality to the original early-scaled
reference or an FP64 oracle. Keep the original probe and its 5% failure.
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
print(f'rank={rank} BUILD start',flush=True)
with world_engram_cpu_initialization():
    model=build_flash_next_vl_model(model_cfg,pg)
model.train()
emb,=tuple(m for m in model.modules() if isinstance(m,FrozenEPNgramEmbedding))
with torch.no_grad():
    for name,p in model.named_parameters():
        if p.is_meta or not p.is_floating_point(): raise RuntimeError(f'invalid parameter {name}')
        ident=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
        owner_rank=rank if p is emb.weight else 0
        gen=torch.Generator(device=p.device).manual_seed((2026+ident+100003*owner_rank)%(2**63-1))
        p.normal_(mean=0.0,std=0.02,generator=gen)
enable_flash_next_full_sft([model],expected_indexers=13,freeze_engram=True)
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

# Two separately initialized guarded optimizers share the same BF16 FSDP
# shards but retain independent FP32 Adam states. Neither performs an update
# until both gradient trajectories have been captured.
temporary_ref=torch.optim.AdamW(params,lr=0.001,weight_decay=0.0,betas=(0.9,0.95),eps=1e-8)
guarded_reference=guarded_cls(temporary_ref,opt_cfg,None,None,model_chunks=[wrapped])
guarded_reference.grad_stats_parallel_group=dist.group.WORLD
ref_opt=guarded_reference.optimizer
ref_opt.initialize()
if set(opt.state)!=set(ref_opt.state): raise RuntimeError('optimizer ownership differs')
for p in opt.state:
    for key in ('master_param','exp_avg','exp_avg_sq','step'):
        if not torch.equal(opt.state[p][key],ref_opt.state[p][key]):
            raise RuntimeError(f'initial optimizer states differ: {key}')

from contextlib import nullcontext
from qwen_sft.megatron.flash_next.update_batch import LossCounts

ga=int(os.environ['TINY_GA'])
if ga != 8:raise RuntimeError('this targeted comparison is only for GA8')
T=96
batches=[]
for mb in range(ga):
    gen=torch.Generator(device='cpu').manual_seed(7001+rank*100+mb)
    real=(96,80,72,88)[(mb+rank)%4]
    ids=torch.randint(20,120,(1,T),generator=gen)
    ids[0,1]=model.model_config.vision_start_token_id;ids[0,2]=model.model_config.image_token_id
    ids[0,3]=model.model_config.vision_end_token_id
    labels=torch.randint(20,120,(1,T),generator=gen)
    mask=torch.zeros((1,T),dtype=torch.float32);mask[0,4:real]=1
    mask[0,6+3*mb]=0
    pixels=torch.randn((4,3*2*16*16),generator=gen,dtype=torch.float32)
    grid=torch.tensor([[1,2,2]],dtype=torch.long)
    pos=torch.arange(T).reshape(1,1,T).expand(3,1,T).contiguous()
    segments=(real,) if real==T else (real,T-real)
    batches.append(SimpleNamespace(input_ids=ids,labels=labels,loss_mask=mask,
        lengths=SimpleNamespace(physical=real),segment_lengths=segments,position_ids=pos,
        pixel_values=pixels,image_grid_thw=grid))

# Production count staging; the reference mask/index construction below is
# independent and is checked against these counts on every microbatch.
local_counts=[batch_loss_counts(batch) for batch in batches]
local_vector=[sum(c.ce for c in local_counts),sum(c.mtp for c in local_counts)]
local_vector += [sum(c.qsa[i] for c in local_counts) for i in range(13)]
global_vector=torch.tensor(local_vector,dtype=torch.int64,device=device)
dist.all_reduce(global_vector,op=dist.ReduceOp.SUM)
global_list=[int(x) for x in global_vector.cpu().tolist()]
global_counts=LossCounts(global_list[0],global_list[1],tuple(global_list[2:]))
if min(global_list)<=0:raise RuntimeError('test requires positive CE/MTP/all thirteen KL counts')

def independent_indices(batch):
    # Express valid positions directly; avoid calling project mtp_supervision_mask.
    ce=[i for i in range(batch.lengths.physical) if int(batch.loss_mask[0,i])]
    mtp=[];start=0
    for length in batch.segment_lengths:
        if start>=batch.lengths.physical:break
        for pos in range(start,start+length-1):
            if int(batch.loss_mask[0,pos+1]):mtp.append(pos)
        start+=length
    return ce,mtp

def independent_loss(output,batch):
    ce,mtp=independent_indices(batch)
    c=batch_loss_counts(batch)
    if (len(ce),len(mtp))!=(c.ce,c.mtp):raise RuntimeError('reference token mask disagrees')
    result=output.ce.float()[0,ce].sum()/global_counts.ce
    result=result+0.1*output.mtp.float()[0,mtp].sum()/global_counts.mtp
    for value,count in zip(output.qsa_sums,global_counts.qsa,strict=True):
        result=result+(0.01/13)*value.float().reshape(())/count
    return result

def local(x):return x.to_local() if isinstance(x,DTensor) else x
named={p:name for name,p in wrapped.named_parameters() if p in opt.state}
if set(named)!=set(opt.state):raise RuntimeError('missing optimizer parameter names')
initial_weights={p:local(p).detach().cpu().clone() for p in opt.state}
initial_master={p:opt.state[p]['master_param'].clone() for p in opt.state}
table_before=hashlib.sha256(emb.weight.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
rng_cpu=torch.get_rng_state().clone()
rng_cuda=torch.cuda.get_rng_state(device).clone()
rng_tracker=tensor_parallel.get_cuda_rng_tracker()
rng_tracker_states={k:v.clone() for k,v in rng_tracker.get_states().items()}
scalar_checks=[]

def run_backward(mode):
    # Identical RNG for both normalization paths and the same-path repeat.
    torch.set_rng_state(rng_cpu.clone())
    torch.cuda.set_rng_state(rng_cuda.clone(),device)
    rng_tracker.set_states({k:v.clone() for k,v in rng_tracker_states.items()})
    opt.zero_grad(set_to_none=True)
    output_grad_hits=[0]*15
    output_grad_nonzero=[0]*15
    local_ce=0
    losses=[]
    for mb,batch in enumerate(batches):
        context=wrapped.no_sync() if mb+1<ga else nullcontext()
        with context:
            output,loss_fn=flash_next_forward_step(iter([batch]),wrapped,
                update_buffer=SimpleNamespace(global_counts=global_counts))
            if not isinstance(output,FlashNextLossOutput) or len(output.qsa_sums)!=13:
                raise RuntimeError('missing CE/MTP/13 QSA outputs')
            for index,tensor in enumerate(output[:15]):
                def record(g,index=index):
                    if not bool(torch.isfinite(g).all().item()):raise RuntimeError('nonfinite output grad')
                    output_grad_hits[index]+=1
                    output_grad_nonzero[index]+=int(bool(g.ne(0).any().item()))
                if not tensor.requires_grad:raise RuntimeError('loss output detached')
                tensor.register_hook(record)
            numerator,local_tokens,_=loss_fn(output)
            if mode=='native':
                # Isolate the loss coefficients in FP32 on identical detached
                # outputs, without traversing or touching the FSDP backward.
                detached=[v.detach().float().clone().requires_grad_() for v in output[:15]]
                probe_output=FlashNextLossOutput.create(detached[0],detached[1],detached[2:],output.qsa_queries)
                native_scalar,_,_=loss_fn(probe_output)
                reference_scalar=independent_loss(probe_output,batch)
                native_grads=torch.autograd.grad(native_scalar,detached,retain_graph=True)
                reference_grads=torch.autograd.grad(reference_scalar,detached)
                max_abs=max(float((a/global_counts.ce-b).abs().max()) if a.numel() else 0.0
                            for a,b in zip(native_grads,reference_grads,strict=True))
                for a,b in zip(native_grads,reference_grads,strict=True):
                    if not torch.allclose(a/global_counts.ce,b,atol=1e-8,rtol=1e-5):
                        raise RuntimeError(f'detached FP32 loss derivative mismatch: {max_abs}')
                scalar_checks.append({'microbatch':mb,'max_abs_derivative_difference':max_abs,
                                      'native_scalar_divided':float(native_scalar.item()/global_counts.ce),
                                      'reference_scalar':float(reference_scalar.item())})
            local_ce+=int(local_tokens.item())
            loss=(numerator if mode in ('native','native_repeat')
                  else independent_loss(output,batch)*global_counts.ce)
            if not bool(torch.isfinite(loss).item()):raise RuntimeError('nonfinite loss')
            losses.append(float(loss.item()))
            loss.backward()
    divisor=torch.tensor(local_ce,dtype=torch.int64,device=device)
    finalize_model_grads([wrapped],num_tokens=divisor,pg_collection=pg)
    torch.cuda.synchronize()
    if divisor is not None and int(divisor.item())!=global_counts.ce:
        raise RuntimeError('global token divisor mismatch')
    if output_grad_hits != [ga]*15 or output_grad_nonzero != [ga]*15:
        raise RuntimeError(f'not all CE/MTP/13 KL outputs propagated: {output_grad_hits} {output_grad_nonzero}')
    gradients={p:(None if p.grad is None else local(p.grad).detach().cpu().clone()) for p in opt.state}
    return gradients,losses

def classify(name):
    if '.vision_model.' in name:return 'vision'
    if '.mtp.' in name and '.indexer.' in name:return 'mtp_indexer'
    if '.mtp.' in name:return 'mtp'
    if '.per_layer_embedding.' in name:return 'ple_non_table'
    if '.indexer.' in name:return 'trunk_indexer'
    if '.mlp.experts.' in name:return 'experts'
    if '.output_layer.' in name:return 'output_head'
    if '.embedding.word_embeddings.' in name:return 'input_embedding'
    return 'trunk_other'

candidate_grad,candidate_loss=run_backward('native')
repeat_grad,repeat_loss=run_backward('native_repeat')
reference_grad,reference_loss=run_backward('reference')
groups={}
import re
indexer_nonzero=[0]*13
for p in opt.state:
    a,b,repeat=candidate_grad[p],reference_grad[p],repeat_grad[p]
    name=named[p];group=classify(name)
    g=groups.setdefault(group,{'shards':0,'nonzero':0,'ref_sq':0.0,'diff_sq':0.0,'max_abs':0.0,'ref_max':0.0,
        'repeat_diff_sq':0.0,'repeat_max_abs':0.0,'bins':{key:{'count':0,'opposite_sign':0,'zero_mismatch':0,
            'ref_sq':0.0,'diff_sq':0.0} for key in ('lt_1e-8','1e-8_to_1e-6','1e-6_to_1e-4','ge_1e-4')}})
    if (a is None)!=(b is None) or (a is None)!=(repeat is None):raise RuntimeError(f'gradient presence differs: {name}')
    if a is None:continue
    if a.shape!=b.shape or a.shape!=repeat.shape or not bool(torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(repeat).all()):
        raise RuntimeError(f'invalid gradient: {name}')
    a,b,repeat=a.float(),b.float(),repeat.float();delta=a-b;repeat_delta=a-repeat
    if bool(b.ne(0).any()):
        match=re.search(r'language_model\.decoder\.layers\.(\d+)\.self_attention\.indexer\.',name)
        if match:
            layer=int(match.group(1))
            if layer in range(3,48,4):indexer_nonzero[(layer-3)//4]+=1
        elif '.mtp.' in name and '.indexer.' in name:
            indexer_nonzero[12]+=1
    g['shards']+=1;g['nonzero']+=int(bool(b.ne(0).any()))
    g['ref_sq']+=float((b.double()*b.double()).sum())
    g['diff_sq']+=float((delta.double()*delta.double()).sum())
    g['repeat_diff_sq']+=float((repeat_delta.double()*repeat_delta.double()).sum())
    if b.numel():
        g['max_abs']=max(g['max_abs'],float(delta.abs().max()));g['ref_max']=max(g['ref_max'],float(b.abs().max()))
        g['repeat_max_abs']=max(g['repeat_max_abs'],float(repeat_delta.abs().max()))
        magnitude=b.abs()
        for key,mask in (('lt_1e-8',magnitude<1e-8),('1e-8_to_1e-6',(magnitude>=1e-8)&(magnitude<1e-6)),
                         ('1e-6_to_1e-4',(magnitude>=1e-6)&(magnitude<1e-4)),('ge_1e-4',magnitude>=1e-4)):
            entry=g['bins'][key];entry['count']+=int(mask.sum())
            entry['opposite_sign']+=int((((a<0)&(b>0))|((a>0)&(b<0)))[mask].sum())
            entry['zero_mismatch']+=int(((a==0)^(b==0))[mask].sum())
            ref_values=b[mask].double();diff_values=delta[mask].double()
            entry['ref_sq']+=float((ref_values*ref_values).sum());entry['diff_sq']+=float((diff_values*diff_values).sum())

# Reference gradients currently belong to p.grad. The guarded optimizer clips
# and updates using the same settings as the candidate, then the shared BF16
# shards are restored and candidate gradients are installed before its update.
reference_step=guarded_reference.step();torch.cuda.synchronize()
if not reference_step[0]:raise RuntimeError('reference optimizer skipped')
reference_weights={p:local(p).detach().cpu().clone() for p in opt.state}
reference_states={p:{key:ref_opt.state[p][key].clone() for key in ('master_param','exp_avg','exp_avg_sq','step')}
                  for p in opt.state}
with torch.no_grad():
    for p in opt.state:
        local(p).copy_(initial_weights[p].to(local(p).device))
        if candidate_grad[p] is None:
            if p.grad is not None:raise RuntimeError('unexpected gradient object')
        else:
            if p.grad is None or tuple(local(p.grad).shape)!=tuple(candidate_grad[p].shape):
                raise RuntimeError('cannot restore candidate gradients')
            local(p.grad).copy_(candidate_grad[p].to(local(p.grad).device))
torch.cuda.synchronize()
candidate_step=guarded_optimizer.step();torch.cuda.synchronize()
if not candidate_step[0]:raise RuntimeError('candidate optimizer skipped')

update_groups={}
for p in opt.state:
    group=classify(named[p]);g=update_groups.setdefault(group,{'shards':0,'master_changed':0,'master_ref_sq':0.0,
        'master_diff_sq':0.0,'master_max_abs':0.0,'bf16_different_elements':0,'m_ref_sq':0.0,'m_diff_sq':0.0,
        'v_ref_sq':0.0,'v_diff_sq':0.0})
    c,r=opt.state[p],reference_states[p]
    for key in ('master_param','exp_avg','exp_avg_sq'):
        if not bool(torch.isfinite(c[key]).all() and torch.isfinite(r[key]).all()):raise RuntimeError('nonfinite optimizer state')
    if not torch.equal(c['step'],r['step']) or int(c['step'].item()) not in (0,1):
        raise RuntimeError('optimizer step mismatch')
    for prefix,key in [('master','master_param'),('m','exp_avg'),('v','exp_avg_sq')]:
        delta=(c[key]-r[key]).double(); rv=r[key].double()
        g[prefix+'_ref_sq']+=float((rv*rv).sum());g[prefix+'_diff_sq']+=float((delta*delta).sum())
        if prefix=='master' and delta.numel():g['master_max_abs']=max(g['master_max_abs'],float(delta.abs().max()))
    g['shards']+=1;g['master_changed']+=int(bool(c['master_param'].ne(initial_master[p]).any()))
    g['bf16_different_elements']+=int(local(p).detach().cpu().ne(reference_weights[p]).sum())

threshold_failures=[]
for group,g in groups.items():
    g['relative_l2']=(g['diff_sq']/max(g['ref_sq'],1e-60))**0.5
    g['repeat_relative_l2']=(g['repeat_diff_sq']/max(g['ref_sq'],1e-60))**0.5
    if g['relative_l2']>0.05 or g['max_abs']>max(1e-7,0.05*g['ref_max']):
        threshold_failures.append({'kind':'gradient','group':group})
for group,g in update_groups.items():
    for key in ('master','m','v'):
        g[key+'_relative_l2']=(g[key+'_diff_sq']/max(g[key+'_ref_sq'],1e-60))**0.5
    if g['master_max_abs']>0.0021:
        threshold_failures.append({'kind':'master_update','group':group})

# Preserve all group measurements even on threshold failure. Both ranks first
# write their diagnostics, then all-reduce the failure flag so a single failing
# rank cannot leave its peer waiting in the later coverage collectives.
(out/f'ga{ga}-rank{rank}-threshold-diagnostics.json').write_text(json.dumps({
    'rank':rank,'ga':ga,'gradients':groups,'updates':update_groups,
    'failures':threshold_failures,'global_counts':global_list,
    'limits':{'gradient_relative_l2':0.05,
              'gradient_max_absolute':'max(1e-7, 0.05*ref_max)',
              'master_max_absolute':0.0021}},indent=2,allow_nan=False)+'\n')
any_threshold_failure=torch.tensor(int(bool(threshold_failures)),dtype=torch.int32,device=device)
dist.all_reduce(any_threshold_failure,op=dist.ReduceOp.MAX)
if int(any_threshold_failure.item()):
    raise RuntimeError(f'gradient or optimizer tolerance failed: {threshold_failures}; peer status collective={int(any_threshold_failure.item())}')

required=('vision','mtp_indexer','mtp','ple_non_table','trunk_indexer','experts','output_head','input_embedding')
coverage=torch.tensor([[groups.get(k,{}).get('nonzero',0),update_groups.get(k,{}).get('master_changed',0)]
                       for k in required],dtype=torch.int64,device=device)
dist.all_reduce(coverage,op=dist.ReduceOp.SUM)
if bool((coverage==0).any().item()):raise RuntimeError(f'missing gradient/update coverage {coverage.tolist()}')
indexer_coverage=torch.tensor(indexer_nonzero,dtype=torch.int64,device=device)
dist.all_reduce(indexer_coverage,op=dist.ReduceOp.SUM)
if bool((indexer_coverage==0).any().item()):raise RuntimeError(f'missing individual QSA indexer gradients {indexer_coverage.tolist()}')
table_after=hashlib.sha256(emb.weight.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
if table_before!=table_after or emb.weight.grad is not None:raise RuntimeError('frozen Engram changed')
report={'rank':rank,'world':2,'ga':ga,'local_counts':local_vector,'global_counts':global_list,
        'candidate_losses':candidate_loss,'repeat_losses':repeat_loss,'reference_losses':reference_loss,
        'fp32_detached_scalar_checks':scalar_checks,
        'gradients':groups,'updates':update_groups,'coverage_groups':list(required),'coverage':coverage.cpu().tolist(),
        'qsa_indexer_nonzero_across_ranks':indexer_coverage.cpu().tolist(),
        'candidate_optimizer_success':bool(candidate_step[0]),'reference_optimizer_success':bool(reference_step[0]),
        'frozen_before':table_before,'frozen_after':table_after,'finite':True,
        'limits':{'gradient_relative_l2':0.05,'gradient_max_absolute':'max(1e-7, 0.05*ref_max)',
                  'master_max_absolute':0.0021},
        'limitations':['random 48-layer tiny EP1/DP2 model, synthetic images; QSA may use dense fallback',
                       'independent normalized loss scaled by global CE before backward and same late divisor',
                       'no original Action58/native Megatron pipeline schedule, no checkpoint/recovery or MFU',
                       'compares local FSDP shards and global group coverage; not every rank owns every parameter']}
(out/f'ga{ga}-rank{rank}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(f'rank={rank} GA={ga} COMPARE PASS',flush=True)
dist.barrier();parallel_state.destroy_model_parallel();dist.destroy_process_group()
