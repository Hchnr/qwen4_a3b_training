"""Two-rank real-image, real-weight GA4 diagnostic: checkpoint group 1 versus 3.

No MFU measurement. The 3-layer vision subgraph does not prove 27-layer or
full-model equivalence. A/B baseline reproducibility is checked before C/A.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
from weights import load_layer_weights, load_other_weights


def _extract_images(pixels, grid, layout='small'):
    """Make four full-frame layouts from the real pack; never truncate a frame."""
    if pixels.ndim != 2 or grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError("invalid pixel/grid dimensions")
    images=[]; start=0
    for shape in grid.tolist():
        if min(shape) < 1:
            raise ValueError("nonpositive frame geometry")
        count=shape[0]*shape[1]*shape[2]
        if start+count > len(pixels):
            raise ValueError("grid exceeds pixel tensor")
        images.append((pixels[start:start+count].contiguous().clone(), torch.tensor([shape],dtype=grid.dtype)))
        start+=count
    if start != len(pixels) or len(images) < 2:
        raise ValueError("grid does not exactly cover at least two real images")
    if layout == 'full':
        if len(images)!=18 or len(pixels)!=17520:
            raise ValueError('full mode requires the verified 18-image 17520-patch fixture')
        orders=(list(range(18)),list(range(1,18))+[0],list(range(2,18))+[0,1],list(reversed(range(18))))
        return tuple((torch.cat([images[i][0] for i in order]),torch.cat([images[i][1] for i in order]))
                     for order in orders)
    if layout != 'small':raise ValueError('unknown layout set')
    a,b=images[0],images[-1]
    return (a,b,(torch.cat((a[0],b[0])),torch.cat((a[1],b[1]))),
            (torch.cat((b[0],a[0])),torch.cat((b[1],a[1]))))


def _tensor_bytes(t):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _rng_digest():
    """Track observable CPU/CUDA and Megatron RNG after each phase."""
    from megatron.core import tensor_parallel
    cpu=hashlib.sha256(_tensor_bytes(torch.random.get_rng_state())).hexdigest()
    cuda=hashlib.sha256(_tensor_bytes(torch.cuda.get_rng_state())).hexdigest()
    obj=tensor_parallel.random.get_cuda_rng_tracker()
    tracker=obj.get_states()
    states={}
    for name,value in sorted(tracker.items()):
        if isinstance(value,torch.Generator):value=value.get_state()
        if not isinstance(value,torch.Tensor):raise TypeError(f'unsupported RNG tracker state: {name}')
        # Hash immediately: get_states may return a shallow mapping to live states.
        states[name]=hashlib.sha256(_tensor_bytes(value)).hexdigest()
    return {'cpu':cpu,'cuda':cuda,'tracker_type':f'{type(obj).__module__}.{type(obj).__qualname__}',
            'tracker_graph_safe':bool(tensor_parallel.random.is_graph_safe_cuda_rng_tracker(obj)),
            'tracker':states}


def _future_rng_probe():
    """Draw and restore future CPU/CUDA/model-parallel samples, including graph-safe generators."""
    from megatron.core import tensor_parallel
    random=tensor_parallel.random
    before=_rng_digest()
    with random._replay_rng_states(*random._get_recompute_rng_states()):
        cpu=torch.rand(8,device='cpu').tolist()
        cuda=torch.rand(8,device='cuda').cpu().tolist()
        with random.get_cuda_rng_tracker().fork():
            tracker=torch.rand(8,device='cuda').cpu().tolist()
    if before!=_rng_digest():raise RuntimeError('RNG sample probe failed to restore source states')
    return {'cpu':cpu,'cuda':cuda,'model_parallel':tracker}


def _snapshot_initial(model):
    entries={f'parameter/{name}':p.detach().cpu().clone() for name,p in model.named_parameters()}
    entries.update({f'buffer/{name}':p.detach().cpu().clone() for name,p in model.named_buffers()})
    if not entries or any(not torch.isfinite(t).all() for t in entries.values() if t.is_floating_point()):
        raise ValueError('invalid initial state')
    return entries


def _fingerprint(entries):
    h=hashlib.sha256()
    for name,t in sorted(entries.items()):
        h.update(f'{name}\0{t.dtype}\0{tuple(t.shape)}\0'.encode());h.update(_tensor_bytes(t))
    return h.hexdigest()


def _checkpoint_manifest(weights,other_weights):
    tensors={f'decoder.layers.{i}.{name}':t for i,layer in enumerate(weights) for name,t in layer.items()}
    tensors.update(other_weights)
    return {name:{'shape':list(t.shape),'dtype':str(t.dtype),'sha256':hashlib.sha256(_tensor_bytes(t)).hexdigest()}
            for name,t in sorted(tensors.items())}


def _compare(reference, candidate):
    """Return descriptive errors plus a predeclared local diagnostic bound."""
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise ValueError('tensor shape or dtype mismatch')
    a=reference.to(dtype=torch.float64);b=candidate.to(dtype=torch.float64);diff=b-a
    ref_bad=int((~torch.isfinite(a)).sum().item());candidate_bad=int((~torch.isfinite(b)).sum().item())
    if ref_bad or candidate_bad:
        return {'shape':list(reference.shape),'dtype':str(reference.dtype),'numel':reference.numel(),
                'reference_nonfinite':ref_bad,'candidate_nonfinite':candidate_bad,
                'max_abs':None,'p99_abs':None,'max_relative_floor_1e-8':None,'p99_relative_floor_1e-8':None,'relative_l2':None,
                'reference_l2':None,'within_1p5pct_plus_1e-8_rms':False}
    error=diff.norm().item();scale=a.norm().item()
    absolute=diff.abs().reshape(-1)
    if absolute.numel():
        k=max(1,math.ceil(absolute.numel()*0.99))
        p99_abs=absolute.kthvalue(k).values.item()
        relative=absolute / a.abs().reshape(-1).clamp_min(1e-8)
        p99_rel=relative.kthvalue(k).values.item();max_rel=relative.max().item()
    else:p99_abs=p99_rel=max_rel=0.0
    return {'shape':list(reference.shape),'dtype':str(reference.dtype),'numel':reference.numel(),
            'reference_nonfinite':0,'candidate_nonfinite':0,'max_abs':absolute.max().item() if absolute.numel() else 0.,
            'p99_abs':p99_abs,'p99_relative_floor_1e-8':p99_rel,'max_relative_floor_1e-8':max_rel,
            'relative_l2':error/max(scale,1e-30), 'reference_l2':scale,
            'within_1p5pct_plus_1e-8_rms':error <= 0.015*scale+1e-8*reference.numel()**0.5}


def _build_vision(provider,weights,other_weights,group):
    from megatron.bridge.models.qwen.qwen3.modeling import model as bridge
    cfg=bridge.get_vision_model_config(provider.vision_config,megatron_config=provider)
    if (cfg.num_layers,cfg.cuda_graph_impl,cfg.recompute_granularity,cfg.recompute_method,
        cfg.recompute_num_layers,cfg.hidden_dropout,cfg.attention_dropout) != (27,'none','full','uniform',3,0,0):
        raise ValueError('candidate provider is not the intended 27-layer group3 configuration')
    if len(weights) not in (3,27) or group not in (1,3) or len(weights)%group:
        raise ValueError('diagnostic requires 3 or 27 complete blocks and groups of 1 or 3')
    cfg.num_layers=len(weights);cfg.recompute_num_layers=group;cfg.deepstack_visual_indexes=[]
    layer_spec=bridge.get_vit_layer_with_transformer_engine_spec()
    layer_spec.submodules.self_attention.module=bridge.Qwen3VLSelfAttention
    merger=bridge.PatchMergerSubmodules(patch_norm=bridge.TENorm,
        linear_fc1=bridge.TEColumnParallelLinear,linear_fc2=bridge.TERowParallelLinear)
    model=bridge.Qwen3VLVisionModel(cfg,layer_spec,merger,
        pg_collection=bridge.ProcessGroupCollection.use_mpu_process_groups())
    model.to(device='cuda',dtype=torch.bfloat16).train()
    with torch.no_grad():
        for layer,state in zip(model.decoder.layers,weights,strict=True):
            params=dict(layer.named_parameters())
            if params.keys()!=state.keys():raise ValueError('checkpoint and visual layer keys differ')
            for name,value in state.items():
                param=params[name]
                if param.shape!=value.shape or param.dtype!=value.dtype or not torch.isfinite(value).all():
                    raise ValueError(f'invalid decoder checkpoint tensor: {name}')
                param.copy_(value)
                if _tensor_bytes(param)!=_tensor_bytes(value):raise RuntimeError(f'checkpoint copy mismatch: {name}')
        other_params={name:param for name,param in model.named_parameters() if not name.startswith('decoder.layers.')}
        if other_params.keys()!=other_weights.keys():
            raise ValueError(f'checkpoint and non-decoder vision keys differ: {other_params.keys() ^ other_weights.keys()}')
        for name,value in other_weights.items():
            param=other_params[name]
            if param.shape!=value.shape or param.dtype!=value.dtype or not torch.isfinite(value).all():
                raise ValueError(f'invalid non-decoder checkpoint tensor: {name}')
            param.copy_(value)
            if _tensor_bytes(param)!=_tensor_bytes(value):raise RuntimeError(f'checkpoint copy mismatch: {name}')
    return model


def _make_stage(provider,weights,other_weights,group,static_compile):
    class Stage(torch.nn.Module):
        def __init__(self):
            super().__init__();self.vision_model=_build_vision(provider,weights,other_weights,group)
            self.language_model=torch.nn.Module();self.language_model.decoder=torch.nn.Module()
            self.language_model.decoder.layers=torch.nn.ModuleList();self.language_model.output_layer=torch.nn.Identity()
        def forward(self,pixels,grid):return self.vision_model(pixels,grid)
    stage=Stage().train()
    from qwen_sft.megatron.vision_grid import enable_host_vision_grid
    enable_host_vision_grid([stage],cache_geometry=True,frame_offsets=True)
    if static_compile:
        from qwen_sft.megatron.compile import compile_model
        compile_model([stage],dynamic=False,vision=True,vision_units=True)
    return stage


def _local(t):
    from torch.distributed.tensor import DTensor
    return t.to_local() if isinstance(t,DTensor) else t


def _make_optimizer(stage):
    """GPU FP32 masters and moments; semantic proxy, not production TE low-bit storage."""
    from torch.distributed.tensor import DTensor
    records=[];groups={0.0:[],0.1:[]}
    for name,p in stage.named_parameters():
        if not p.requires_grad or not isinstance(p,DTensor):
            raise ValueError(f'expected trainable FSDP2 DTensor parameter: {name}')
        local=_local(p).detach()
        if local.device.type!='cuda' or local.dtype!=torch.bfloat16:
            raise ValueError('FSDP2 shard must be GPU BF16')
        master=torch.nn.Parameter(local.float().clone())
        records.append((name,p,master));groups[0.0 if p.ndim==1 or name.endswith('.bias') else 0.1].append(master)
    optim=torch.optim.AdamW([{'params':values,'weight_decay':decay} for decay,values in groups.items() if values],
                            lr=1e-5,betas=(0.9,0.95),eps=1e-8,fused=True)
    return optim,records


def _step_optimizer(optim,records):
    import torch.distributed as dist
    total=torch.zeros((),device='cuda',dtype=torch.float64)
    for name,param,master in records:
        if param.grad is None:raise RuntimeError(f'missing gradient: {name}')
        master.grad=_local(param.grad).detach().float().clone()
        total+=master.grad.double().square().sum()
    dist.all_reduce(total,op=dist.ReduceOp.SUM)
    norm=total.sqrt().item()
    if not math.isfinite(norm):raise RuntimeError('nonfinite global gradient norm before optimizer')
    factor=min(1.0,1.0/(norm+1e-6))
    for _,_,master in records:master.grad.mul_(factor)
    optim.step()
    states=(tensor for _,_,master in records for tensor in (master,optim.state[master]['exp_avg'],optim.state[master]['exp_avg_sq']))
    if _distributed_any(_tensors_have_nonfinite(states)):
        raise RuntimeError('nonfinite master or optimizer state after update')
    with torch.no_grad():
        for _,param,master in records:_local(param).copy_(master.to(torch.bfloat16))
    return norm


class RNGMismatch(RuntimeError):
    def __init__(self, update, slot, reference, observed):
        super().__init__(f'cross-lane RNG mismatch at update={update}, slot={slot}')
        self.update=update;self.slot=slot;self.reference=reference;self.observed=observed


def _verify_microbatch_rng(rng, expected_rng, update, slot):
    if expected_rng is None:return
    prefix=f'{update}/{slot}/'
    reference={key:value for key,value in expected_rng.items() if key.startswith(prefix)}
    observed={key:value for key,value in rng.items() if key.startswith(prefix)}
    if _distributed_any(reference!=observed):
        raise RNGMismatch(update,slot,reference,observed)


def _run(rank,provider,weights,other_weights,images,group,updates,static_compile,pixel_grads,seed,expected_initial=None,
         expected_rng=None, forward_graph=None):
    import torch.distributed as dist
    from megatron.core import tensor_parallel
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from torch.distributed.fsdp import FSDPModule
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule
    from qwen_sft.megatron.vision_grid import copy_vision_grid
    torch.manual_seed(seed);tensor_parallel.model_parallel_cuda_manual_seed(seed)
    stage=_make_stage(provider,weights,other_weights,group,static_compile)
    initial=_snapshot_initial(stage);fingerprint=_fingerprint(initial)
    fingerprints=[None]*dist.get_world_size();dist.all_gather_object(fingerprints,fingerprint)
    if len(set(fingerprints))!=1 or (expected_initial is not None and fingerprint!=expected_initial):
        raise RuntimeError(f'initial model states do not match: {fingerprints}, {expected_initial}')
    ddp=SimpleNamespace(reshard_after_forward=True,finalize=lambda:None)
    cfg=SimpleNamespace(transformer_impl='transformer_engine',recompute_granularity='full')
    with _torch_fsdp2_dense_schedule(forward_prefetch=False,accumulate_layers=0,accumulate_vision=True,vision_stack=True):
        wrapper=native.TorchFullyShardedDataParallel(cfg,ddp,stage,process_group=dist.group.WORLD)
    owner=stage.vision_model.decoder
    if not isinstance(owner,FSDPModule) or any(isinstance(x,FSDPModule) for x in owner.modules() if x is not owner):
        raise RuntimeError('vision decoder is not a single FSDP2 unit')
    optim,records=_make_optimizer(stage);outcomes={};rng={};active={'step':None,'slot':None};calls=[]
    def capture_boundary(index,phase,event,value=None):
        if forward_graph is not None and phase == 'forward' and index%3 != (0 if event == 'before' else 2):
            return
        key=f"{active['step']}/{active['slot']}/{phase}/{index}/{event}"
        if key in rng:raise RuntimeError(f'duplicate layer event {key}')
        rng[key]=_rng_digest();calls.append(key)
        if forward_graph is not None and phase=='forward' and event=='after' and active['step']==0:
            if not isinstance(value,torch.Tensor):raise RuntimeError('missing group output')
            rng[f"{active['step']}/{active['slot']}/group_output/{index}"]=hashlib.sha256(_tensor_bytes(value)).hexdigest()
    def make_pre(index):
        @torch.compiler.disable
        def before(_module,_args):
            phase='replay' if torch.is_grad_enabled() else 'forward'
            capture_boundary(index,phase,'before')
        return before
    def make_post(index):
        @torch.compiler.disable
        def after(_module,_args,_output):
            phase='replay' if torch.is_grad_enabled() else 'forward'
            capture_boundary(index,phase,'after',_output[0])
        return after
    hooks=[]
    for index,layer in enumerate(owner.layers):
        hooks.extend((layer.register_forward_pre_hook(make_pre(index)),layer.register_forward_hook(make_post(index))))
    graphs=None
    if forward_graph:
        from forward_graph import VisionForwardGraphs

        random=tensor_parallel.random
        with random._replay_rng_states(*random._get_recompute_rng_states()):
            donor=_make_stage(provider,weights,other_weights,group,static_compile).vision_model.decoder.layers
        graphs=VisionForwardGraphs(owner,donor,generation=lambda:active['step'],frames=lambda:active['frames'],
                                  group_observer=lambda i,event,value:capture_boundary(i*3+(2 if event=='after' else 0),
                                                                                      'forward',event,value))
    if forward_graph is not None:
        torch.cuda.reset_peak_memory_stats()
        start_retries=torch.cuda.memory_stats()['num_alloc_retries']
    for update in range(updates):
        optim.zero_grad(set_to_none=True)
        for _,param,_ in records:param.grad=None
        for slot in range(4):
            active.update(step=update,slot=slot)
            cpu_pixels,cpu_grid=images[(slot+rank)%len(images)]
            pixels=cpu_pixels.to(device='cuda',dtype=torch.bfloat16).detach().requires_grad_(pixel_grads)
            grid=copy_vision_grid(cpu_grid,'cuda')
            if graphs is not None:
                active['frames']=tuple(h*w for t,h,w in cpu_grid.tolist() for _ in range(t))
            with (graphs.install() if graphs is not None else nullcontext()):
                output,deep=wrapper(pixels,grid)
            if deep or not output.numel() or not torch.isfinite(output).all():raise RuntimeError('invalid vision output')
            rng[f'{update}/{slot}/forward']=_rng_digest()
            generator=torch.Generator(device='cuda').manual_seed(9187+seed*137+1009*rank+31*update+slot)
            upstream=torch.randn(output.shape,device='cuda',dtype=torch.float32,generator=generator)/output.numel()**0.5
            (output.float()*upstream/4).sum().backward()
            grads=(_local(param.grad) for _,param,_ in records if param.grad is not None)
            if _distributed_any(_tensors_have_nonfinite(grads)):
                raise RuntimeError(f'nonfinite gradient at update={update}, slot={slot}')
            rng[f'{update}/{slot}/backward']=_rng_digest()
            rng[f'{update}/{slot}/future_samples']=_future_rng_probe()
            _verify_microbatch_rng(rng,expected_rng,update,slot)
            outcomes[f'{update}/{slot}/output']=output.detach().cpu().clone()
            if pixel_grads:
                if pixels.grad is None:raise RuntimeError('missing optional pixel gradient')
                outcomes[f'{update}/{slot}/input_grad']=pixels.grad.detach().cpu().clone()
            elif pixels.grad is not None:
                raise RuntimeError('pixels unexpectedly require gradients')
            for phase in ('forward','replay'):
                for index in range(len(weights)):
                    for event in ('before','after'):
                        key=f'{update}/{slot}/{phase}/{index}/{event}'
                        if forward_graph is not None and phase == 'forward' and index%3 != (0 if event=='before' else 2):
                            continue
                        if key not in rng:raise RuntimeError(f'missing layer event {key}')
            for index in range(len(weights)):
                for event in ('before','after'):
                    original=rng.get(f'{update}/{slot}/forward/{index}/{event}')
                    if original is None and forward_graph is not None:
                        continue
                    replay=rng[f'{update}/{slot}/replay/{index}/{event}']
                    if original!=replay:
                        raise RuntimeError(f'layer RNG replay mismatch: group={group}, update={update}, '
                                           f'slot={slot}, layer={index}, event={event}, '
                                           f'forward={original}, replay={replay}')
            shard_group,=owner._get_fsdp_state()._fsdp_param_groups
            if shard_group.is_unsharded != (slot<3):raise RuntimeError('invalid GA4 vision parameter residency')
        for name,param,_ in records:
            if param.grad is None:raise RuntimeError(f'missing gradient {name}')
            outcomes[f'{update}/grad/{name}']=_local(param.grad).detach().cpu().clone()
        grad_norm=_step_optimizer(optim,records)
        outcomes[f'{update}/grad_norm']=torch.tensor([grad_norm],dtype=torch.float64)
        for name,param,master in records:
            outcomes[f'{update}/weight/{name}']=_local(param).detach().cpu().clone()
            outcomes[f'{update}/master/{name}']=master.detach().cpu().clone()
            state=optim.state[master]
            for key in ('exp_avg','exp_avg_sq'):
                if state[key].dtype!=torch.float32 or state[key].device.type!='cuda':raise RuntimeError('invalid Adam state')
                outcomes[f'{update}/{key}/{name}']=state[key].detach().cpu().clone()
    if graphs is not None:
        if graphs.hits != updates*4*9 or graphs.fallbacks or graphs.snapshot.refreshes != updates:
            raise RuntimeError(f'incomplete no-grad graph coverage: {graphs.hits}, {graphs.fallbacks}, {graphs.snapshot.refreshes}')
        if len(graphs.layouts)!=3 or any(len(layout.graphs)!=9 for layout in graphs.layouts.values()):
            raise RuntimeError('expected three layouts, each capturing nine groups once')
        print(json.dumps({'rank':rank,'forward_graph_replays':graphs.hits,'graph_recaptures':0,
                          'weight_refreshes':graphs.snapshot.refreshes,'weight_snapshot_bytes':graphs.snapshot.bytes}),flush=True)
    if forward_graph is not None:
        retries=torch.cuda.memory_stats()['num_alloc_retries']-start_retries
        print(json.dumps({'rank':rank,'forward_graph':forward_graph,'allocator_retries':retries,
                          'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()}),flush=True)
        if retries:
            raise RuntimeError('allocator retry during the visual forward graph gate')
    for hook in hooks:hook.remove()
    del optim,wrapper,stage;torch.cuda.synchronize();dist.barrier()
    return outcomes,rng,fingerprint,calls


def _compare_bundles(reference,trial):
    if reference.keys()!=trial.keys():raise RuntimeError('comparison tensor names differ')
    return {name:_compare(value,trial[name]) for name,value in reference.items()}


def _tensors_have_nonfinite(tensors):
    return any(not torch.isfinite(value).all().item() for value in tensors)


def _has_nonfinite(comparisons):
    return any(v['reference_nonfinite'] or v['candidate_nonfinite'] for v in comparisons.values())


def _distributed_any(value):
    import torch.distributed as dist
    flag=torch.tensor([int(value)],device='cuda')
    dist.all_reduce(flag,op=dist.ReduceOp.MAX)
    return bool(flag.item())


def _diagnostic(args,rank,provider,weights,other_weights,images):
    """Collect A/B/C/D at each frozen seed without converting a failed baseline to PASS."""
    manifest=_checkpoint_manifest(weights,other_weights)
    args.scratch.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        lanes={};rngs={};orders={};initial=None
        lane_order=[]
        for lane,group in (('A',1),('B',1),('C',3),('D',3)):
            print(json.dumps({'event':'diagnostic_lane_start','rank':rank,'seed':seed,'lane':lane,'group':group}),flush=True)
            try:
                outcome,rng,initial_seen,calls=_run(rank,provider,weights,other_weights,images,group,args.updates,
                                                    args.static_compile,args.pixel_grads,seed,initial,rngs.get('A'))
            except RNGMismatch as exc:
                path=args.scratch/f'rank-{rank}-seed-{seed}.json'
                with path.open('x') as f:
                    json.dump({'status':'INCONCLUSIVE_BASELINE_RNG' if lane=='B' else 'HARD_ERROR_RNG_MISMATCH',
                               'seed':seed,'rank':rank,'failed_lane':lane,'lane_order':lane_order+[lane],
                               'update':exc.update,'slot':exc.slot,'reference':exc.reference,
                               'observed':exc.observed,'completed_rng':rngs},f,indent=2,allow_nan=False)
                raise
            if initial is None:initial=initial_seen
            lanes[lane]=outcome;rngs[lane]=rng;orders[lane]=calls;lane_order.append(lane)
            nonfinite=_distributed_any(_tensors_have_nonfinite(outcome.values()))
            if nonfinite:
                path=args.scratch/f'rank-{rank}-seed-{seed}.json'
                with path.open('x') as f:
                    json.dump({'status':'HARD_ERROR_NONFINITE_LANE','seed':seed,'rank':rank,
                               'failed_lane':lane,'lane_order':lane_order,'rng':rngs},f,indent=2,allow_nan=False)
                raise RuntimeError('nonfinite lane: diagnostic stopped immediately')
            if lane!='A':
                mismatch=_distributed_any(rngs[lane]!=rngs['A'])
                if mismatch:
                    path=args.scratch/f'rank-{rank}-seed-{seed}.json'
                    with path.open('x') as f:
                        json.dump({'status':'HARD_ERROR_RNG_MISMATCH','seed':seed,'rank':rank,
                                   'failed_lane':lane,'lane_order':lane_order,'rng':rngs,
                                   'layer_call_order':orders},f,indent=2,allow_nan=False)
                    raise RuntimeError('cross-lane RNG mismatch: diagnostic stopped immediately')
            if lane=='B':
                baseline=_compare_bundles(lanes['A'],lanes['B'])
                failed=_distributed_any(_has_nonfinite(baseline))
                if failed:
                    path=args.scratch/f'rank-{rank}-seed-{seed}.json'
                    with path.open('x') as f:
                        json.dump({'status':'HARD_ERROR_NONFINITE_BASELINE','seed':seed,'rank':rank,
                                   'comparisons':{'B/A':baseline},'rng':rngs},f,indent=2,allow_nan=False)
                    raise RuntimeError('nonfinite baseline: diagnostic stopped before candidates')
        pairs=(('B','A'),('C','A'),('D','A'),('D','B'),('D','C'))
        comparisons={f'{trial}/{ref}':_compare_bundles(lanes[ref],lanes[trial]) for trial,ref in pairs}
        failed=_distributed_any(any(_has_nonfinite(x) for x in comparisons.values()))
        result={'status':'HARD_ERROR_NONFINITE' if failed else 'INCONCLUSIVE_DIAGNOSTIC',
                'rank':rank,'world':2,'seed':seed,'layers':args.layers,'layout':args.layout,'ga':4,
                'updates':args.updates,'fixture_sha256':args.fixture_sha256,'archive_sha256':os.environ.get('Q35_GATE_ARCHIVE_SHA'),
                'static_compile':args.static_compile,'pixel_grads':args.pixel_grads,'initial_sha256':initial,
                'checkpoint_manifest':manifest,'checkpoint_weight_scope':'all_vision_parameters' if args.layers==27 else 'patch_position_merger_and_3_decoder_layers',
                'baseline_within_preregistered_limit':all(v['within_1p5pct_plus_1e-8_rms'] for v in comparisons['B/A'].values()),
                'rng_equal':{f'{trial}/{ref}':rngs[trial]==rngs[ref] for trial,ref in pairs},
                'comparisons':comparisons,'rng':rngs,'lane_order':lane_order,'layer_call_order':orders,
                'limitations':'Diagnostic only, never a PASS or full-stage prerequisite. Vision subgraph, two ranks; torch GPU FP32 AdamW rather than TE low-bit optimizer. Hooks may break graphs.'}
        path=args.scratch/f'rank-{rank}-seed-{seed}.json'
        with path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps({'event':'diagnostic_seed_done','rank':rank,'seed':seed,'status':result['status'],
                          'baseline_within_limit':result['baseline_within_preregistered_limit'],'path':str(path)}),flush=True)
        if failed:raise RuntimeError('nonfinite candidate: diagnostic stopped')


def run(args):
    import torch.distributed as dist
    from megatron.core import parallel_state,tensor_parallel
    from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator,destroy_num_microbatches_calculator
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe
    rank,local_rank,world=(int(os.environ[k]) for k in ('RANK','LOCAL_RANK','WORLD_SIZE'))
    if world!=2:raise ValueError('gate requires precisely two ranks')
    torch.cuda.set_device(local_rank)
    if torch.cuda.get_device_capability()!=(9,0):raise RuntimeError('gate requires H100')
    dist.init_process_group('nccl',timeout=timedelta(minutes=30));parallel_state.initialize_model_parallel()
    init_num_microbatches_calculator(rank,global_batch_size=8,micro_batch_size=1,data_parallel_size=2)
    tensor_parallel.model_parallel_cuda_manual_seed(3201)
    try:
        if hashlib.sha256(args.fixture.read_bytes()).hexdigest()!=args.fixture_sha256:
            raise ValueError('real pixel fixture SHA256 mismatch')
        fixture=torch.load(args.fixture,map_location='cpu',weights_only=True)
        images=_extract_images(fixture['pixels_full'],fixture['grid_full'],args.layout)
        if args.forward_graph:
            # Three distinct frame orders, all using the complete real pack.
            images=(images[0],images[1],images[-1])
        settings=load_run_settings(args.config)
        if settings.train.vision_recompute_group_size!=3:raise ValueError('expected group3 recipe')
        provider=build_recipe(settings,args.scratch).model
        weights=[load_layer_weights(args.checkpoint,i) for i in range(args.layers)]
        other_weights=load_other_weights(args.checkpoint)
        if any(len(s)!=12 or any(v.dtype!=torch.bfloat16 or not torch.isfinite(v).all() for v in s.values()) for s in weights):
            raise ValueError('invalid checkpoint visual weights')
        if len(other_weights)!=9:raise ValueError('expected nine checkpoint tensors outside the vision decoder layers')
        if args.diagnostic:
            _diagnostic(args,rank,provider,weights,other_weights,images)
            return
        baseline_group=3 if args.forward_graph else 1
        baseline_graph_flag=False if args.forward_graph else None
        a,rng_a,initial,calls_a=_run(rank,provider,weights,other_weights,images,baseline_group,args.updates,
                                     args.static_compile,args.pixel_grads,3201,forward_graph=baseline_graph_flag)
        b,rng_b,_,calls_b=_run(rank,provider,weights,other_weights,images,baseline_group,args.updates,
                               args.static_compile,args.pixel_grads,3201,initial,forward_graph=baseline_graph_flag)
        if a.keys()!=b.keys():raise RuntimeError('baseline tensor names differ')
        comparisons={'baseline':{name:_compare(reference,b[name]) for name,reference in a.items()}}
        baseline_ok=all(x['within_1p5pct_plus_1e-8_rms'] for x in comparisons['baseline'].values())
        rng_baseline_ok=rng_a==rng_b
        baseline_failed=torch.tensor([int(not baseline_ok or not rng_baseline_ok)],device='cuda')
        dist.all_reduce(baseline_failed,op=dist.ReduceOp.MAX)
        if baseline_failed.item():
            status='INCONCLUSIVE_BASELINE';rng_c=None;calls_c=None;rng_candidate_ok=None
        else:
            c,rng_c,_,calls_c=_run(rank,provider,weights,other_weights,images,3,args.updates,args.static_compile,
                                   args.pixel_grads,3201,initial,forward_graph=True if args.forward_graph else None)
            if a.keys()!=c.keys():raise RuntimeError('candidate tensor names differ')
            comparisons['candidate']={name:_compare(reference,c[name]) for name,reference in a.items()}
            candidate_ok=all(x['within_1p5pct_plus_1e-8_rms'] for x in comparisons['candidate'].values())
            if args.forward_graph:
                candidate_ok=candidate_ok and all(_tensor_bytes(a[k])==_tensor_bytes(c[k])
                    for k in a if k.startswith('0/') and k.endswith('/output'))
            rng_candidate_ok=rng_a==rng_c
            status='PASS_LOCAL' if candidate_ok and rng_candidate_ok else 'FAIL_CANDIDATE'
        args.scratch.mkdir(parents=True,exist_ok=True)
        result={'status':status,'rank':rank,'world':world,'layers':args.layers,'updates':args.updates,'ga':4,
                'fixture_sha256':args.fixture_sha256,'initial_sha256':initial,'static_compile':args.static_compile,
                'archive_sha256':os.environ.get('Q35_GATE_ARCHIVE_SHA'),
                'layout':args.layout,'pixel_grads':args.pixel_grads,'upstream':'seeded nonuniform per token/channel',
                'forward_graph':args.forward_graph,
                'baseline_rng_equal':rng_baseline_ok,'candidate_rng_equal':rng_candidate_ok,
                'rng_baseline':rng_a,'rng_baseline_b':rng_b,'rng_candidate':rng_c,
                'layer_call_order_baseline':calls_a,'layer_call_order_baseline_b':calls_b,'layer_call_order_candidate':calls_c,
                'checkpoint_weight_scope':'all_vision_parameters' if args.layers==27 else 'patch_position_merger_and_3_decoder_layers',
                'checkpoint_manifest':_checkpoint_manifest(weights,other_weights),
                'comparisons':comparisons,'limitations':'Vision subgraph only. GPU fused torch AdamW uses FP32 masters, not production TE low-bit storage. Not full VLM, DP8, or MFU. Instrumentation may cause graph breaks.'}
        path=args.scratch/f'rank-{rank}.json'
        with path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps({'rank':rank,'status':status,'tensor_count':len(a),'path':str(path)}),flush=True)
        local=torch.tensor([int(status!='PASS_LOCAL')],device='cuda');dist.all_reduce(local,op=dist.ReduceOp.MAX)
        if local.item():raise RuntimeError('at least one rank did not pass the local gate')
    finally:
        destroy_num_microbatches_calculator();parallel_state.destroy_model_parallel();dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--fixture',type=Path,required=True);parser.add_argument('--fixture-sha256',required=True)
    parser.add_argument('--scratch',type=Path,required=True);parser.add_argument('--updates',type=int,default=3)
    parser.add_argument('--eager',dest='static_compile',action='store_false')
    parser.add_argument('--pixel-grads',action='store_true',help='additional diagnostic; training pixels do not require grad')
    parser.add_argument('--layout',choices=('small','full'),default='small')
    parser.add_argument('--layers',type=int,choices=(3,27),default=3)
    parser.add_argument('--diagnostic',action='store_true',help='record A/B/C/D regardless of baseline tolerance; never a PASS')
    parser.add_argument('--forward-graph',action='store_true',help='try the opt-in initial-forward graphs after native group3 A/B')
    parser.add_argument('--seeds',type=int,nargs='+',default=(143,144,145))
    parser.set_defaults(static_compile=True);args=parser.parse_args()
    if args.updates<2:parser.error('at least two updates required')
    if args.forward_graph and (args.diagnostic or args.layout!='full' or args.layers!=27 or not args.static_compile):
        parser.error('forward graph gate requires strict native controls, full images, 27 layers and static compile')
    if args.diagnostic and (len(args.seeds)<3 or len(set(args.seeds))!=len(args.seeds)):
        parser.error('diagnostics require at least three distinct frozen seeds')
    run(args)

if __name__=='__main__':main()
