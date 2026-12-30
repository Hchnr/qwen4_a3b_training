"""Cold two-GPU BF16 MFSDP 2K eager/static-Inductor A/A and A/B probe.

Diagnostic: random tiny weights/images with layer, vision and MTP replay;
no optimizer, clipping, checkpoint, full-size model or sixteen-rank topology.
The metadata observer and cold compilation alter execution; never time MFU here.
"""
import json
import os
import atexit
from contextlib import nullcontext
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

if os.environ.get('QWEN_FLASH_QSA_SHARED_TEACHER') not in (None, '0'):
    raise RuntimeError('shared teacher candidate is forbidden in the dtype probe')
os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT']='1'

rank=int(os.environ['RANK']); local_rank=int(os.environ['LOCAL_RANK']); out=Path(os.environ['FLASH_TINY_RUN'])
assert int(os.environ['WORLD_SIZE'])==2 and local_rank in (0,1)
if out.name not in ('a1','a2','b1','b2'): raise RuntimeError('invalid static-compile test arm')
if os.environ.get('QWEN_FLASH_CE_CHUNK_TOKENS') is not None:
    raise RuntimeError('this 2K probe deliberately does not use the 4K CE64 candidate')
if os.environ.get('QWEN_FLASH_QSA_PRECAST_TEACHER') not in (None, '0'):
    raise RuntimeError('QSA precast must remain disabled in all arms')
os.environ['QWEN_FLASH_QSA_PRECAST_TEACHER'] = '0'
compiled = out.name[0] == 'b'
torch.cuda.set_device(local_rank); device=torch.device('cuda', local_rank)
torch.set_num_threads(2)
dist.init_process_group('nccl',device_id=device)
parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,
                                         expert_model_parallel_size=1,expert_tensor_parallel_size=1)
tensor_parallel.model_parallel_cuda_manual_seed(2026)
raw=json.loads(Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json').read_text())
cfg=proxy_config(raw)
cfg['text_config']['num_hidden_layers']=48
cfg['text_config']['layer_types']=raw['text_config']['layer_types']
cfg['text_config']['num_experts_per_tok']=10
cfg['text_config']['max_position_embeddings']=2048
cfg['text_config']['indexer_budget']=2048
model_cfg=AutoBridge.from_hf_config(Qwen4ExpConfig.from_dict(cfg)).get_model_config()
t=model_cfg.transformer
for k,v in [('tensor_model_parallel_size',1),('pipeline_model_parallel_size',1),('context_parallel_size',1),
            ('expert_model_parallel_size',1),('expert_tensor_parallel_size',1),('moe_router_load_balancing_type','none'),
            ('moe_aux_loss_coeff',0.0),('bf16',True),('params_dtype',torch.bfloat16),('perform_initialization',False),
            ('use_cpu_initialization',False),('ple_embedding_sharding','ep'),('ple_freeze_ngram_embeddings',True),
            ('moe_single_grouped_weight',False),('moe_single_grouped_bias',False),('calculate_per_token_loss',True)]:
    setattr(t,k,v)
if getattr(t, 'fp8', None) not in (None, False):
    raise RuntimeError('FP8 is forbidden in this BF16 diagnostic')
model_cfg.seq_length=2048; model_cfg.init_model_with_meta_device=False
if (t.qsa_indexer_budget != 2048 or t.qsa_indexer_compress_ratio != 4
        or t.qsa_force_sparse or t.tensor_model_parallel_size != 1 or t.context_parallel_size != 1):
    raise RuntimeError('proxy QSA settings cannot trigger release-budget dense sentinel')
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
def hash_tensors(named):
    digest=hashlib.sha256()
    for name, value in named:
        if value is None or value.is_meta:
            raise RuntimeError(f'unhashable tensor: {name}')
        value=value.detach().contiguous().cpu()
        digest.update(name.encode()); digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode()); digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
weights_sha=hash_tensors(list(model.named_parameters()) + list(model.named_buffers()))
# Match native production order exactly: Float16Module is inside MFSDP v2.
from qwen_sft.megatron.flash_next.recompute import enable_flash_next_recompute
enable_flash_next_recompute([model],vision=True,mtp=True)
from qwen_sft.megatron.compile import compile_model, megatron_compiler_boundaries
from torch._dynamo.utils import counters
torch._dynamo.reset()
counters.clear()
torch._dynamo.config.suppress_errors = False
# Keep the same pinned eager boundaries for both arms; only B requests
# Module.compile.  Scope remains active through the forward and backward.
compiler_boundaries = megatron_compiler_boundaries(qwen4=False)
compiler_boundaries.__enter__()
atexit.register(compiler_boundaries.__exit__, None, None, None)
# Test-only workaround for the observed a01 record_stream tracing failure.
# Both arms execute the exact original helper inside the existing side-stream
# scope; only its tracing is disabled. No TE or production code is patched.
from megatron.core.transformer.moe import token_dispatcher
from flash_static_compile_moe_boundary import eager_moe_metadata_transfer
metadata_boundary = eager_moe_metadata_transfer(token_dispatcher, enabled=True)
metadata_boundary.__enter__()
atexit.register(metadata_boundary.__exit__, None, None, None)
if compiled:
    compile_model([model], dynamic=False, vision=False)
if (getattr(model.language_model, '_compiled_call_impl', None) is not None) != compiled:
    raise RuntimeError('language-model compile mode does not match arm')
float16=Float16Module(t,model)
ddp=DistributedDataParallelConfig(use_megatron_fsdp=True,megatron_fsdp_version=2,
    data_parallel_sharding_strategy='optim_grads_params',expert_data_parallel_sharding_strategy='optim_grads_params',
    megatron_fsdp_main_params_dtype=torch.bfloat16,megatron_fsdp_main_grads_dtype=torch.float32,
    overlap_grad_reduce=False,average_in_collective=False)
wrapped=FullyShardedDataParallelV2(t,ddp,float16,device=device,pg_collection=pg)
T=2048; real=1246; segments=(701,545,802); gen=torch.Generator(device='cpu').manual_seed(312+rank)
ids=torch.randint(20,120,(1,T),generator=gen)
ids[0,1]=model.model_config.vision_start_token_id; ids[0,2]=model.model_config.image_token_id
ids[0,3]=model.model_config.vision_end_token_id
labels=torch.randint(20,120,(1,T),generator=gen)
mask=torch.ones((1,T),dtype=torch.float32); mask[0,:4]=0; mask[0,real:]=0
pixels=torch.randn((4,3*2*16*16),generator=gen,dtype=torch.float32)
grid=torch.tensor([[1,2,2]],dtype=torch.long)
pos=torch.cat((torch.arange(701),torch.arange(545),torch.arange(802))).reshape(1,1,T).expand(3,1,T).contiguous()
batch=SimpleNamespace(input_ids=ids,labels=labels,loss_mask=mask,lengths=SimpleNamespace(physical=real),
                      segment_lengths=segments,position_ids=pos,pixel_values=pixels,image_grid_thw=grid)
inputs_sha=hash_tensors([('ids',ids),('labels',labels),('mask',mask),('pixels',pixels),('grid',grid),('pos',pos)])
counts=batch_loss_counts(batch)
from flash_qsa_dtype_observer import observe_qsa
from qwen_sft.megatron.flash_next import qsa_native, qsa_attention
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import _DENSE_QSA_SELECTION
import sys
from collections import Counter
arm=out.name
if arm not in ('a1','a2','b1','b2'): raise RuntimeError('test-only arm must be a1/a2/b1/b2')
mode=arm[0].upper()
print(f'rank={rank} START observed forward+backward',flush=True)
kind=Path(__file__).with_name('kind.txt').read_text().strip()
if kind not in ('model', 'capture'):
    raise RuntimeError('invalid MFSDP probe kind')
if kind == 'capture':
    from flash_static_compile_capture import capture_initial_forward
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
    def rng_provider():
        states={'cpu':torch.random.get_rng_state(), 'cuda':torch.cuda.get_rng_state(device)}
        tracker=get_cuda_rng_tracker().get_states()
        if not isinstance(tracker,dict): raise RuntimeError('invalid Megatron RNG tracker state')
        states.update({f'tracker.{key}':value for key,value in tracker.items()})
        return states
    capture_context=capture_initial_forward(model,rank=rank,out=out,rng_provider=rng_provider)
else:
    capture_context=nullcontext(None)
with capture_context as capture, \
     observe_qsa(qsa_attention,qsa_native,model,required_dense=_DENSE_QSA_SELECTION,
                 capture=None if capture is None else capture.qsa) as qsa_records:
    output,loss_fn=flash_next_forward_step(iter([batch]),wrapped,update_buffer=SimpleNamespace(global_counts=counts))
    # PLE layers are not checkpointed and execute their first forward with
    # gradients enabled. Close the capture window by forward boundary, not by
    # grad mode; checkpoint replay during backward must not be captured again.
    if capture is not None:
        capture.mark_forward_done()
    if not isinstance(output,FlashNextLossOutput) or len(output)!=16:
        raise RuntimeError('invalid loss contract')
    numerator,local_tokens,logs=loss_fn(output)
    if not torch.isfinite(numerator) or local_tokens.item()!=int(mask.sum()):
        raise RuntimeError('invalid loss')
    loss_values={'numerator':float(numerator.detach().cpu()),
                 'ce':output.ce.detach().float().cpu().tolist(),
                 'mtp_ce':output.mtp.detach().float().cpu().tolist(),
                 'qsa_sums':[float(value.detach().cpu()) for value in output.qsa_sums],
                 'qsa_queries':list(output.qsa_queries)}
    loss_tensors={'numerator':numerator.detach().cpu().clone(),
                  'ce':output.ce.detach().cpu().clone(),'mtp_ce':output.mtp.detach().cpu().clone()}
    loss_tensors.update({f'qsa_{i}':value.detach().cpu().clone() for i,value in enumerate(output.qsa_sums)})
    numerator.backward()
    finalize_model_grads([wrapped],num_tokens=None,pg_collection=pg)
capture_result=None if capture is None else capture.finish()
torch.cuda.synchronize()
def local(value): return value.to_local() if isinstance(value,DTensor) else value
grads={}; sharded=0
for name,param in wrapped.named_parameters():
    if isinstance(param,DTensor) and any(p.is_shard() for p in param.placements): sharded+=1
    if param.grad is not None:
        grad=local(param.grad).detach().cpu().clone()
        if not torch.isfinite(grad).all(): raise RuntimeError(f'nonfinite grad: {name}')
        grads[name]=grad
if not sharded or not grads: raise RuntimeError('missing MFSDP sharded gradients')
if (len(qsa_records)!=26 or len({r['name'] for r in qsa_records})!=13
        or any(count!=2 for count in Counter(r['name'] for r in qsa_records).values())
        or sum(r['mtp'] for r in qsa_records)!=2):
    raise RuntimeError(f'expected 13 QSA calls plus replay, got {len(qsa_records)}')
graphs = int(counters['stats'].get('unique_graphs', 0))
if compiled and graphs < 1:
    raise RuntimeError('static-Inductor arm executed no observable compiled graph')
module_hashes={}
for name,module in tuple(sys.modules.items()):
    if not (name.startswith('qwen_sft.') or name.startswith('megatron.bridge.models.qwen.qwen4_exp.')
            or name in ('megatron.core.distributed.fsdp.mcore_adapter_v2',
                        'megatron.core.activation_policy.recompute.checkpointing',
                        'megatron.core.tensor_parallel.random','flash_qsa_dtype_observer',
                        'flash_qsa_precast_inject','flash_qsa_precast_candidate')):
        continue
    path=getattr(module,'__file__',None)
    if path and Path(path).is_file():
        module_hashes[name]={'path':path,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
report={'rank':rank,'world':dist.get_world_size(),'torch':torch.__version__,'cuda':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(device),'weights_sha256':weights_sha,'inputs_sha256':inputs_sha,
        'torch_tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
        'torch_float32_matmul_precision':torch.get_float32_matmul_precision(),
        'torch_num_threads':torch.get_num_threads(),
        'qsa_dense_implicit':os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT'],
        'qsa_precast_teacher':qsa_native.precast_teacher_enabled(),
        'tf32_env':{k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')},
        'qsa':qsa_records,'loss':loss_values,'sharded_parameters':sharded,'gradient_tensors':len(grads),
        'test_only_mode':mode,'physical_tokens':T,'real_tokens':real,'segment_lengths':segments,
        'static_moe_boundary':True,
        'static_compile_enabled':compiled,'static_compile_dynamic':False if compiled else None,
        'static_compile_fullgraph':False if compiled else None,
        'dynamo_unique_graphs':graphs,
        'dynamo_graph_breaks':{str(k)[:240]:int(v) for k,v in counters['graph_break'].items()},
        'dynamo_frames':{str(k):int(v) for k,v in counters['frames'].items()},
        'capture':capture_result,
        'cuda_peak_allocated':torch.cuda.max_memory_allocated(),'cuda_peak_reserved':torch.cuda.max_memory_reserved(),
        'module_hashes':module_hashes,'model':'BF16 Float16Module in Megatron MFSDP v2; random tiny',
        'limitations':['EP1 DP2; synthetic inputs','QSA observer can affect graph capture',
                       'one cold pass does not establish shape stability or throughput',
                       'no CE64, optimizer step, checkpoint, full model or MFU']}
(out/f'rank-{rank}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
torch.save(grads,out/f'rank-{rank}-gradients.pt')
torch.save(loss_tensors,out/f'rank-{rank}-loss-tensors.pt')
print(f'rank={rank} SUCCESS observed={len(qsa_records)} gradients={len(grads)}',flush=True)
dist.barrier(); parallel_state.destroy_model_parallel(); dist.destroy_process_group()
