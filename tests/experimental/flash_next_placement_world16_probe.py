"""Two-node EP8/EDP2 Megatron FSDP-v2 proxy, one clipped CPU AdamW update.

Diagnostic only: random tiny weights/images; no full-size model, real checkpoint,
checkpoint/resume, or production recipe path. Exactly 16 ranks are required.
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
assert int(os.environ['WORLD_SIZE'])==16 and local_rank in range(8)
torch.cuda.set_device(local_rank); device=torch.device('cuda', local_rank)
torch.set_num_threads(4)
dist.init_process_group('nccl',device_id=device)
parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,
                                         expert_model_parallel_size=8,expert_tensor_parallel_size=1)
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
            ('expert_model_parallel_size',8),('expert_tensor_parallel_size',1),('moe_router_load_balancing_type','none'),
            ('moe_aux_loss_coeff',0.0),('moe_token_dispatcher_type','alltoall'),('bf16',True),('params_dtype',torch.bfloat16),('perform_initialization',False),
            ('use_cpu_initialization',False),('ple_embedding_sharding','ep'),('ple_freeze_ngram_embeddings',True),
            ('moe_single_grouped_weight',False),('moe_single_grouped_bias',False),('calculate_per_token_loss',True)]:
    setattr(t,k,v)
model_cfg.seq_length=96; model_cfg.init_model_with_meta_device=False
pg=ProcessGroupCollection.use_mpu_process_groups()
ep_members=dist.get_process_group_ranks(pg.ep)
edp_members=dist.get_process_group_ranks(pg.expt_dp)
expected_ep=list(range((rank//8)*8,(rank//8+1)*8))
expected_edp=[rank%8,rank%8+8]
if ep_members!=expected_ep or edp_members!=expected_edp:
    raise RuntimeError(f'EP/EDP group mismatch: {ep_members=} {edp_members=}')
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
        owner_rank=rank if p is emb.weight else (rank % 8 if '.mlp.experts.' in name else 0)
        gen=torch.Generator(device=p.device).manual_seed((2026+ident+100003*owner_rank)%(2**63-1))
        p.normal_(mean=0.0,std=0.02,generator=gen)
enable_flash_next_full_sft([model],expected_indexers=13,freeze_engram=True)
from qwen_sft.megatron.flash_next.recompute import enable_flash_next_recompute
from qwen_sft.megatron.flash_next.expert_diagnostic import install_diagnostic_placement
import time
mode=os.environ['FLASH_PLACEMENT_MODE']
if mode not in ('baseline','placed'): raise RuntimeError('invalid test mode')
enable_flash_next_recompute([model])
placement_sha=os.environ['FLASH_PLACEMENT_SHA']
peak_before_migration=torch.cuda.max_memory_allocated(device)
migration_seconds=0.0
if mode=='placed':
    # Synthetic tiny weights only: no genuine HF proof is claimed in this test.
    model._qwen_sft_fresh_import_replay={'test_only_random_weights':True}
    start=time.monotonic()
    install_diagnostic_placement([model],os.environ['FLASH_PLACEMENT_FILE'],placement_sha,
                                 ep=8,experts=16,trunk_layers=48,topk=10)
    torch.cuda.synchronize(); migration_seconds=time.monotonic()-start
peak_after_migration=torch.cuda.max_memory_allocated(device)
routers=[layer.mlp.router for layer in model.language_model.decoder.layers]+[model.mtp.decoder.layers[0].mlp.router]
route_calls=[0]*len(routers)
for i,router in enumerate(routers):
    def count(_module,_args,_output,index=i):route_calls[index]+=1
    router.register_forward_hook(count)
prepare_flash_next_fsdp_model([model],init=None,expected_world_size=16,expected_frozen_engram=True,
                              require_verified_import=False,dedicated_frozen_lookup_group=True)
model.cuda(device)
owner=emb._frozen_host_engram_owner
if owner.checkpoint_weight.device.type!='cpu' or emb.weight.requires_grad: raise RuntimeError('frozen CPU owner invalid')
def sha_tensor_cpu(value):
    data=value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()
frozen_before=sha_tensor_cpu(owner.checkpoint_weight)
# Match native production order exactly: Float16Module is inside MFSDP v2.
float16=Float16Module(t,model)
ddp=DistributedDataParallelConfig(use_megatron_fsdp=True,megatron_fsdp_version=2,
    data_parallel_sharding_strategy='optim_grads_params',expert_data_parallel_sharding_strategy='optim_grads_params',
    megatron_fsdp_main_params_dtype=torch.bfloat16,megatron_fsdp_main_grads_dtype=torch.float32,
    overlap_grad_reduce=False,average_in_collective=False)
wrapped=FullyShardedDataParallelV2(t,ddp,float16,device=device,pg_collection=pg)
params=[p for p in wrapped.parameters() if p.requires_grad]
opt_cfg=OptimizerConfig(optimizer='adam',lr=0.001,weight_decay=0.0,adam_beta1=0.9,adam_beta2=0.95,
                        adam_eps=1e-8,bf16=True,clip_grad=0.0001,use_precision_aware_optimizer=True)
factory=partial(BucketedCPUShardAdamW,bucket_bytes=8<<20,pageable_master=False,
                synchronize_preflight=True,progress_bytes=1<<20)
guarded_cls=make_cpu_fsdp_optimizer(FullyShardedOptimizer,owner_key='cpu_adamw_owners',
                                   load_owner_key='cpu_adamw_owners',optimizer_factory=factory,
                                   enforce_global_finite=True)
temporary=torch.optim.AdamW(params,lr=0.001,weight_decay=0.0,betas=(0.9,0.95),eps=1e-8)
guarded=guarded_cls(temporary,opt_cfg,None,None,model_chunks=[wrapped])
guarded.grad_stats_parallel_group=dist.group.WORLD
opt=guarded.optimizer
opt.initialize()

from contextlib import nullcontext
from qwen_sft.megatron.flash_next.update_batch import LossCounts

ga=2; T=96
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
local_counts=[batch_loss_counts(batch) for batch in batches]
local_vector=[sum(c.ce for c in local_counts),sum(c.mtp for c in local_counts)]
local_vector += [sum(c.qsa[i] for c in local_counts) for i in range(13)]
global_vector=torch.tensor(local_vector,dtype=torch.int64,device=device)
dist.all_reduce(global_vector,op=dist.ReduceOp.SUM)
global_list=[int(x) for x in global_vector.cpu().tolist()]
global_counts=LossCounts(global_list[0],global_list[1],tuple(global_list[2:]))
if min(global_list)<=0: raise RuntimeError('positive CE/MTP/all 13 QSA counts required')

def local(x):return x.to_local() if isinstance(x,DTensor) else x
named={p:name for name,p in wrapped.named_parameters() if p in opt.state}
if set(named)!=set(opt.state):raise RuntimeError('missing optimizer parameter names')
initial_master={named[p]:opt.state[p]['master_param'].detach().cpu().clone() for p in opt.state}
opt.zero_grad(set_to_none=True)
losses=[]; components=[]; ce_counts=0
for mb,batch in enumerate(batches):
    with (wrapped.no_sync() if mb+1<ga else nullcontext()):
        main_reports=[];aux_reports=[]
        output,loss_fn=flash_next_forward_step(iter([batch]),wrapped,
            update_buffer=SimpleNamespace(global_counts=global_counts),
            loss_reports=main_reports,auxiliary_reports=aux_reports)
        if not isinstance(output,FlashNextLossOutput) or len(output.qsa_sums)!=13:
            raise RuntimeError('missing CE/MTP/13 QSA outputs')
        loss,local_tokens,_=loss_fn(output)
        if not bool(torch.isfinite(loss).item()):raise RuntimeError('nonfinite loss')
        if len(main_reports)!=1 or len(aux_reports)!=1:raise RuntimeError('missing component reports')
        aux=aux_reports[0]
        components.append({'ce_sum':float(main_reports[0][0].item()),'ce_tokens':int(local_tokens.item()),
                           'mtp_sum':float(aux['mtp_sum'].item()),'mtp_tokens':int(aux['mtp_tokens']),
                           'qsa_sums':[float(v.item()) for v in aux['qsa_sums']],
                           'qsa_queries':list(aux['qsa_queries'])})
        losses.append(float(loss.item()));ce_counts+=int(local_tokens.item())
        loss.backward()
num_tokens=torch.tensor(ce_counts,dtype=torch.int64,device=device)
finalize_model_grads([wrapped],num_tokens=num_tokens,pg_collection=pg)
torch.cuda.synchronize()
if int(num_tokens.item())!=global_counts.ce:raise RuntimeError('token divisor mismatch')
if min(route_calls)<ga or max(route_calls)>ga*2:
    raise RuntimeError(f'unexpected route/recompute count {route_calls}')
# Retain all local optimizer-owned gradient and state shards for an independent
# cross-run, semantic-expert-ID comparison. This test is explicitly synthetic.
before={}
for p in opt.state:
    grad=None if p.grad is None else local(p.grad).detach().cpu().clone()
    if grad is not None and not bool(torch.isfinite(grad).all()):raise RuntimeError('nonfinite gradient')
    before[named[p]]={'grad':grad,'initial_master':initial_master[named[p]]}
step=guarded.step();torch.cuda.synchronize()
if not step[0]:raise RuntimeError('optimizer skipped update')
if step[1] is None or not float(step[1]) > 0.0001:
    raise RuntimeError('synthetic test did not exercise gradient clipping')
for p in opt.state:
    state=opt.state[p]
    before[named[p]].update(weight=local(p).detach().cpu().clone(),
                            master=state['master_param'].detach().cpu().clone(),
                            m=state['exp_avg'].detach().cpu().clone(),v=state['exp_avg_sq'].detach().cpu().clone(),
                            step=int(state['step'].item()))
for name,entry in before.items():
    if any(not bool(torch.isfinite(value).all()) for value in entry.values() if isinstance(value,torch.Tensor)):
        raise RuntimeError(f'nonfinite state: {name}')
report={'rank':rank,'world':16,'mode':mode,'ga':ga,'losses':losses,'components':components,'optimizer_step':bool(step[0]),
        'reported_grad_norm':float(step[1]) if step[1] is not None else None,
        'route_calls':route_calls,'recompute_layers':list(model.language_model.flash_checkpoint_indices),
        'migration_seconds':migration_seconds,'peak_before_migration':peak_before_migration,
        'peak_after_migration':peak_after_migration,'peak_allocated':torch.cuda.max_memory_allocated(device),
        'peak_reserved':torch.cuda.max_memory_reserved(device),'placement_sha256':placement_sha,
        'frozen_before_sha256':frozen_before,
        'frozen_after_sha256':sha_tensor_cpu(owner.checkpoint_weight),
        'limitations':['random tiny 48-layer model, synthetic images and data','EP8/EDP2 across two nodes',
                       'test-only fake replay marker, no real HF weights or verification',
                       'no production checkpoint, resume or performance/MFU validation']}
torch.save({'report':report,'states':before},out/f'{mode}-rank{rank}.pt')
(out/f'{mode}-rank{rank}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(f'rank={rank} {mode} COMPLETE',flush=True)
dist.barrier();parallel_state.destroy_model_parallel();dist.destroy_process_group()
