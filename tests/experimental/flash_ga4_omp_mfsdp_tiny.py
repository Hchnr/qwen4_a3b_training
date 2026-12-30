"""Two GPU EP1/DP2 Megatron FSDP-v2 Flash-Next proxy, three configurable OMP2/OMP8/OMP16 CPU AdamW updates.

Diagnostic: random tiny weights/images, no checkpoint, with production clipping, no replay,
no full-size model, no sixteen-rank topology and no production recipe path.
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
ref_threads=int(os.environ.get('FLASH_TINY_REFERENCE_THREADS','2'))
candidate_threads=int(os.environ.get('FLASH_TINY_CANDIDATE_THREADS','8'))
if ref_threads not in (2,8,16) or candidate_threads not in (2,8,16) or ref_threads==candidate_threads:
    raise ValueError('test threads must be different counts from 2, 8, 16')
assert int(os.environ['WORLD_SIZE'])==2 and local_rank in (0,1)
torch.cuda.set_device(local_rank); device=torch.device('cuda', local_rank)
torch.set_num_threads(ref_threads)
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
opt_cfg=OptimizerConfig(optimizer='adam',lr=0.001,weight_decay=0.0,adam_beta1=0.9,adam_beta2=0.95,
                        adam_eps=1e-8,bf16=True,clip_grad=1.0,use_precision_aware_optimizer=True)
thread_events=[]
def build_guarded(overlap):
    factory=partial(BucketedCPUShardAdamW,bucket_bytes=8<<20,pageable_master=False,
                    synchronize_preflight=True, progress=thread_events.append)
    cls=make_cpu_fsdp_optimizer(FullyShardedOptimizer,owner_key='cpu_adamw_owners',
                                load_owner_key='cpu_adamw_owners',optimizer_factory=factory,
                                enforce_global_finite=True)
    fused = True if os.environ.get('FLASH_TINY_FUSED') == '1' else None
    temporary=torch.optim.AdamW(params,lr=0.001,weight_decay=0.0,betas=(0.9,0.95),eps=1e-8,fused=fused)
    wrapped_opt=cls(temporary,opt_cfg,None,None,model_chunks=[wrapped])
    wrapped_opt.grad_stats_parallel_group=dist.group.WORLD
    wrapped_opt.optimizer.initialize()
    return wrapped_opt
reference=build_guarded(False);candidate=build_guarded(False)
ref_opt=reference.optimizer;candidate_opt=candidate.optimizer
if set(ref_opt.state)!=set(candidate_opt.state):raise RuntimeError('optimizer ownership mismatch')
mode_keys=('fused','foreach','differentiable','capturable')
ref_modes=[{k:g.get(k) for k in mode_keys} for g in ref_opt._cpu_optimizer.param_groups]
candidate_modes=[{k:g.get(k) for k in mode_keys} for g in candidate_opt._cpu_optimizer.param_groups]
if ref_modes!=candidate_modes:raise RuntimeError('AdamW execution mode differs')
print(f'rank={rank} ADAMW_GROUP_MODES={ref_modes}',flush=True)
T=96; gen=torch.Generator(device='cpu').manual_seed(312+rank)
ids=torch.randint(20,120,(1,T),generator=gen)
ids[0,1]=model.model_config.vision_start_token_id;ids[0,2]=model.model_config.image_token_id
ids[0,3]=model.model_config.vision_end_token_id
labels=torch.randint(20,120,(1,T),generator=gen)
mask=torch.ones((1,T),dtype=torch.float32);mask[0,:4]=0
pixels=torch.randn((4,3*2*16*16),generator=gen,dtype=torch.float32)
grid=torch.tensor([[1,2,2]],dtype=torch.long)
pos=torch.arange(T).reshape(1,1,T).expand(3,1,T).contiguous()
batch=SimpleNamespace(input_ids=ids,labels=labels,loss_mask=mask,lengths=SimpleNamespace(physical=T),
                      segment_lengths=(T,),position_ids=pos,pixel_values=pixels,image_grid_thw=grid)
counts=batch_loss_counts(batch)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
if not isinstance(float16,FsdpModule) or not float16.is_root() or not float16._backward_pre_hooks:
    raise RuntimeError('missing actual Float16Module FSDP root and hook')
def local(x):return x.to_local() if isinstance(x,DTensor) else x

table_before=hashlib.sha256(emb.weight.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
results=[]
for step in range(3):
    ref_opt.zero_grad(set_to_none=True)
    output,loss_fn=flash_next_forward_step(iter([batch]),wrapped,update_buffer=SimpleNamespace(global_counts=counts))
    if not isinstance(output,FlashNextLossOutput) or len(output)!=16:raise RuntimeError('invalid loss contract')
    numerator,local_tokens,logs=loss_fn(output)
    if not torch.isfinite(numerator) or local_tokens.item()!=int(mask.sum()):raise RuntimeError('invalid loss')
    numerator.backward()
    finalize_model_grads([wrapped],num_tokens=None,pg_collection=pg);torch.cuda.synchronize()
    grads={p:local(p.grad).detach().cpu().clone() for p in ref_opt.state if p.grad is not None}
    if not grads or any(not bool(torch.isfinite(g).all()) for g in grads.values()):raise RuntimeError('invalid grads')
    initial={p:local(p).detach().cpu().clone() for p in ref_opt.state}
    os.environ['QWEN_FLASH_DIAGNOSTIC_OMP_THREADS']=str(ref_threads);os.environ['OMP_NUM_THREADS']=str(ref_threads);torch.set_num_threads(ref_threads)
    first=reference.step();torch.cuda.synchronize()
    if not first[0]:raise RuntimeError('baseline skipped')
    clipped={p:local(p.grad).detach().cpu().clone() for p in grads}
    baseline={p:local(p).detach().cpu().clone() for p in ref_opt.state}
    for p in ref_opt.state:local(p).data.copy_(initial[p])
    for p,g in grads.items():local(p.grad).data.copy_(g)
    torch.cuda.synchronize()
    os.environ['QWEN_FLASH_DIAGNOSTIC_OMP_THREADS']=str(candidate_threads);os.environ['OMP_NUM_THREADS']=str(candidate_threads);torch.set_num_threads(candidate_threads)
    second=candidate.step();torch.cuda.synchronize()
    errors=[]
    if not second[0] or float(first[1])!=float(second[1]):errors.append('skip or grad norm mismatch')
    for p,g in clipped.items():
        if not torch.equal(local(p.grad).detach().cpu(),g):errors.append('clipped gradient mismatch')
    for p in ref_opt.state:
        if not torch.equal(local(p).detach().cpu(),baseline[p]):errors.append('BF16 weight mismatch')
        for key in ('master_param','exp_avg','exp_avg_sq','step'):
            if not torch.equal(ref_opt.state[p][key],candidate_opt.state[p][key]):errors.append(f'{key} mismatch')
    actual=[(e.get("diagnostic_omp_requested"),e.get("diagnostic_omp_actual")) for e in thread_events if e.get("phase")=="bucket_updates_start"]
    if actual != [(ref_threads,ref_threads),(candidate_threads,candidate_threads)] * (step+1): errors.append(f"thread event mismatch {actual}")
    reports=[None]*dist.get_world_size();dist.all_gather_object(reports,errors)
    if any(reports):raise RuntimeError(f'OMP numerical mismatch across WORLD: {reports}')
    if candidate_opt.poisoned or candidate_opt.pending_global_commit:raise RuntimeError('candidate not committed')
    sync_model_weights_from_main_weights(wrapped.module.parameters());torch.cuda.synchronize()
    table_after=hashlib.sha256(emb.weight.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    if table_after!=table_before or emb.weight.grad is not None:raise RuntimeError('frozen table changed')
    result={'step':step+1,'loss':float(numerator.item()),'grad_norm':float(second[1]),
            'gradient_shards':len(grads),'compared_shards':len(ref_opt.state),
            'all_gradients_weights_master_m_v_step_match':True,'frozen_sha256':table_after}
    results.append(result)
    print(f'rank={rank} GUARDED_STEP={step+1} result={json.dumps(result)}',flush=True)
report={'rank':rank,'world':2,'steps':results,'omp_threads_compared':[ref_threads,candidate_threads],'candidate_bucket_bytes':candidate_opt.bucket_bytes,
        'candidate_peak_staging_bytes':candidate_opt.peak_staging_bytes,
        'adamw_group_modes':candidate_modes, 'actual_thread_events':actual,
        'torch_cuda_max_allocated':torch.cuda.max_memory_allocated(),
        'limitations':['tiny random model and synthetic input','two ranks only; not WORLD16',
                       'no checkpoint/recovery','not end-to-end performance or MFU']}
(out/f'omp-mfsdp2-rank-{rank}.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
dist.barrier();parallel_state.destroy_model_parallel();dist.destroy_process_group()
