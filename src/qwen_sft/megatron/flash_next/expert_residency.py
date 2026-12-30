"""One-unit BF16 expert residency experiment for a fresh GA4 diagnostic.

Default off. The observe/hold modes share identical instrumentation; hold
retains a selected EDP2 FSDP expert unit until finish_grad_sync explicitly
reshards it before the optimizer. This is not a production or checkpoint path.
The wrapper touches private pinned MFSDP-v2 lifecycle APIs and requires real
multi-rank, multi-step correctness and memory tests before any use.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import re
from types import MethodType

import torch
import torch.distributed as dist

ENV='QWEN_FLASH_EXPERT_RESIDENCY'
MAX_ELEMENTS=350_000_000
# Bounds logical backing-store bytes, including DBuffer padding. CUDA allocator
# overhead, fragmentation and the rest of the model require separate monitoring.
MAX_GATHER_BUFFER_BYTES=700*1024*1024
EXPECTED_GA=4
PINNED_LIFECYCLE_SHA256={
    'fsdp_module':'7c8f33517dab0cdf60b948ab0dabf034162c444901a71a41d019ed72e9c3fdc5',
    'parameter_group':'89ae689f146392e0baa2fc28d302d4f7166ccc7bbbb4b107c4111dafe555a479',
    'context':'24e3bb18fae24fc36c354b4af907f11d5793bf53ba5ced97c703ccba3882dc56',
    'dbuffer':'e77908d367a91e3207b6aad317d789a5b34fc09a98f82a18c8602ca2b7e5e5d6',
    'module_utils':'1e6ab823651cfdafb1fdb23407600608113e1464af3a19ddea87fee40d2eee0b',
    'schedule_policy':'e2ae24f98c0b3cb451622191a85b8893f2dcd5be3ad4fb0da761d4a64566fd80',
    'adapter':'ec6df5e0fe313c3aece766aef80cc06962373adfab812a9beeda7df7170eb661',
    'finalize':'bed6e8bfde238af8fbd9056ac995dc5e82e27eeeb6848440e145b95b082a14b5',
    'schedule':'0a20eef69c78263eedf06369363da4bb1ae6755a37ac06e3f83d5a20c5649a11',
}


def _verify_pinned_lifecycle():
    """Reject upstream drift before touching private MFSDP lifecycle methods."""
    from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import FsdpParameterGroup
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.context import FsdpContext
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.dbuffer import DBuffer
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module_utils import get_parameter_owner
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.schedule_policy import SchedulePolicy
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.pipeline_parallel.schedules import forward_backward_no_pipelining
    definitions={'fsdp_module':FsdpModule,'parameter_group':FsdpParameterGroup,'context':FsdpContext,
                 'dbuffer':DBuffer,'module_utils':get_parameter_owner,'schedule_policy':SchedulePolicy,
                 'adapter':FullyShardedDataParallelV2,'finalize':finalize_model_grads,
                 'schedule':forward_backward_no_pipelining}
    actual={}
    for key,definition in definitions.items():
        path=inspect.getsourcefile(definition)
        if not path:raise RuntimeError(f'pinned lifecycle source missing: {key}')
        with open(path,'rb') as stream:actual[key]=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=PINNED_LIFECYCLE_SHA256:raise RuntimeError(f'pinned MFSDP lifecycle changed: {actual}')
    return actual


def parse_residency(value):
    """None disables; otherwise accept observe:layer or hold:layer (0–47)."""
    if value is None:return None
    if not isinstance(value,str) or re.fullmatch(r'(observe|hold):(0|[1-9][0-9]?)',value) is None:
        raise ValueError(f'{ENV} must be observe:N or hold:N for one decoder layer')
    mode,layer=value.split(':');layer=int(layer)
    if layer>47:raise ValueError('expert residency layer must be in 0..47')
    return mode,layer


def _event_names(group):
    events=group._unshard_events
    if not isinstance(events,dict):raise RuntimeError('unsupported MFSDP event inventory')
    return {getattr(key,'name',key) for key in events}


def _assert_bindings(module, *, unsharded):
    for group in module._parameter_groups:
        owner=group._owning_module()
        if owner is not module:raise RuntimeError('expert parameter owner changed')
        for item in group.fsdp_parameters:
            expected=item.unsharded if unsharded else item.sharded
            for name in item.fqns:
                if owner.get_parameter(name) is not expected:
                    raise RuntimeError(f'expert parameter binding mismatch: {name}')


def _assert_cached_group(group):
    if (_event_names(group)!={'FORWARD','BACKWARD'} or group._model_weight_is_stale
            or not group._unsharded_model_weight.is_allocated
            or len({id(event) for event in group._unshard_events.values()})!=1):
        raise RuntimeError('expert unit lacks one shared, live BF16 unshard event')


def _assert_active(module):
    for group in module._parameter_groups:
        _assert_cached_group(group)
    _assert_bindings(module,unsharded=True)


def _assert_clean(module):
    if getattr(module.phase,'name',None)!='RESTING':
        raise RuntimeError('expert unit did not finish backward before optimizer')
    if any(_event_names(group) or group._unsharded_model_weight.is_allocated
           for group in module._parameter_groups):
        raise RuntimeError('expert unit retained stale unshard events before optimizer')
    _assert_bindings(module,unsharded=False)


class ResidencyController:
    """Installed only after a WORLD structural agreement, and never resumable."""
    def __init__(self,module,context,optimizer,*,mode,layer,rank,out):
        self.module=module;self.context=context;self.optimizer=optimizer
        self.mode=mode;self.layer=layer;self.rank=rank;self.out=Path(out)
        self.flushing=False;self.ready=False;self.poisoned=False;self.gathers=0
        self.suppressed=0;self.reshards=0;self.step=0;self._undos=[]
        self.backward_reshards=0

    def _override(self,obj,name,value):
        # Do not overwrite another library's per-instance instrumentation.
        if name in vars(obj):raise RuntimeError(f'instance already overrides {name}')
        setattr(obj,name,value)
        self._undos.append(lambda:delattr(obj,name))

    def install(self):
        m=self.module;ctx=self.context;opt=self.optimizer;state=self
        original_reshard=m.reshard;original_finish=ctx.finish_grad_sync;original_step=opt.step
        def reshard(this):
            if state.poisoned:raise RuntimeError('expert residency was poisoned')
            try:
                state.reshards+=1
                # In the pinned MFSDP implementation, the selected unit's
                # post_backward calls reshard while its phase is BACKWARD.
                # Recompute post_forward uses a separate rowwise-only release.
                if not state.flushing and getattr(this.phase,'name',None)=='BACKWARD':
                    if state.backward_reshards >= EXPECTED_GA:
                        raise RuntimeError('too many expert backward completions')
                    expected=('REDUCE_INNER_ONLY' if state.backward_reshards < EXPECTED_GA-1
                              else 'REDUCE_OUTER')
                    actual=getattr(state.context.gradient_finalization_mode,'name',None)
                    if actual!=expected:
                        raise RuntimeError(f'expert gradient finalization mode mismatch: expected {expected}, got {actual}')
                    state.backward_reshards+=1
                if state.flushing or state.mode=='observe':return original_reshard()
                _assert_active(this)
                # Preserve native shard bindings and the native stream edge while
                # retaining only the gathered storage/events for the next use.
                this.bind_sharded_parameters()
                state.context.allgather_stream.wait_stream(state.context.current_stream())
                _assert_bindings(this,unsharded=False)
                state.suppressed+=1
                return None
            except BaseException:
                state.poisoned=True
                raise
        def finish(*args,**kwargs):
            if state.poisoned or state.ready:raise RuntimeError('unexpected expert residency finalization')
            state.flushing=True
            try:
                if state.backward_reshards!=EXPECTED_GA:
                    raise RuntimeError(f'expert residency expected {EXPECTED_GA} backward completions before finalization, got {state.backward_reshards}')
                result=original_finish(*args,**kwargs)
                _assert_clean(m)
                state.ready=True
                return result
            except BaseException:
                state.poisoned=True
                raise
            finally:state.flushing=False
        def step(*args,**kwargs):
            if state.poisoned or not state.ready or state.gathers<1:
                raise RuntimeError('optimizer called before expert unit was finalized')
            _assert_clean(m)
            try:result=original_step(*args,**kwargs)
            except BaseException:
                state.poisoned=True
                raise
            try:
                if not isinstance(result,tuple) or not result or result[0] is not True:
                    raise RuntimeError('optimizer did not report a successful update')
                _assert_clean(m)
                state.step+=1
                row={'rank':state.rank,'step':state.step,'mode':state.mode,'layer':state.layer,
                     'group_allgather_calls':state.gathers,'reshard_calls':state.reshards,
                     'suppressed_reshards':state.suppressed,'backward_reshards':state.backward_reshards,
                     'clean_before_optimizer':True}
                directory=state.out/'expert_residency';directory.mkdir(parents=True,exist_ok=True)
                path=directory/f'rank_{state.rank:05d}.jsonl'
                with path.open('x' if state.step==1 else 'a',encoding='utf-8') as stream:
                    stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                    stream.flush()
            except BaseException:
                state.poisoned=True
                raise
            state.gathers=state.reshards=state.suppressed=state.backward_reshards=0
            state.ready=False
            return result
        self._override(m,'reshard',MethodType(reshard,m))
        self._override(ctx,'finish_grad_sync',finish)
        self._override(opt,'step',step)
        for group in m._parameter_groups:
            original=group._allgather_model_weight
            def count(*args,_original=original,**kwargs):
                state.gathers+=1
                return _original(*args,**kwargs)
            self._override(group,'_allgather_model_weight',count)
            original_unshard=group.unshard_parameters
            def unshard(*args,_group=group,_original=original_unshard,**kwargs):
                if state.poisoned or state.ready:raise RuntimeError('unshard outside an active update')
                try:
                    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                        raise RuntimeError('expert residency does not support CUDA graph capture')
                    if _event_names(_group):_assert_cached_group(_group)
                    result=_original(*args,**kwargs)
                    # BF16's native cached-event fast path returns without binding.
                    # Prefetch can call this before compute, as in the original path.
                    _group.bind_unsharded_parameters()
                    return result
                except BaseException:
                    state.poisoned=True
                    raise
            self._override(group,'unshard_parameters',unshard)
        def forward_check(this,_args):
            if state.poisoned or state.ready:raise RuntimeError('forward entered before next update was ready')
            try:_assert_active(this)
            except BaseException:
                state.poisoned=True
                raise
        handle=m.register_forward_pre_hook(forward_check,prepend=False)
        self._undos.append(handle.remove)
        return self

    def undo(self):
        while self._undos:self._undos.pop()()


def _inspect_adapter(wrapped, optimizer, layer, *, rank, world_size):
    from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.context import FsdpContext
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import FsdpParameterGroup, DBuffer
    lifecycle=_verify_pinned_lifecycle()
    if world_size!=16 or not isinstance(wrapped,FullyShardedDataParallelV2):
        raise ValueError('requires one WORLD16 MFSDP v2 wrapped model')
    if getattr(wrapped.config,'fp8',None) or getattr(wrapped.config,'fp4',None):
        raise ValueError('requires BF16 without FP8/FP4')
    if getattr(wrapped.config,'moe_router_topk',None)!=10:
        raise ValueError('requires true Top-10 routing')
    if any(getattr(wrapped.config,name,None)!=value for name,value in (
            ('tensor_model_parallel_size',1),('pipeline_model_parallel_size',1),
            ('context_parallel_size',1),('expert_model_parallel_size',8))):
        raise ValueError('requires TP=PP=CP=1 and EP8')
    if getattr(wrapped.config,'overlap_moe_expert_parallel_comm',False):
        raise ValueError('requires the native no-pipeline, non-overlapped expert schedule')
    wanted=re.compile(r'(?:^|\.)language_model\.decoder\.layers\.'+str(layer)+r'\.mlp\.experts$')
    found=[(name,module) for name,module in wrapped.named_modules() if wanted.search(name)]
    if len(found)!=1:raise RuntimeError(f'expected exactly one expert unit, got {len(found)}')
    name,module=found[0]
    if (not isinstance(module,FsdpModule) or module._has_delayed_weight_gradients
            or not module._schedule_policy.register_hooks):
        raise RuntimeError('expert unit missing MFSDP or has delayed weight gradients')
    context=module.context
    if (not isinstance(context,FsdpContext) or context is not wrapped.module.context
            or context.autograd_completes_execution or not wrapped.module.is_root() or module.is_root()
            or getattr(context.gradient_finalization_mode,'name',None)!='REDUCE_OUTER'
            or getattr(context.prefetch_order,'name',None)!='RECORDED'
            or context.use_symmetric_memory or module not in context._module_names):
        raise RuntimeError('unsupported MFSDP context/finalization lifecycle')
    for method in ('pre_forward','post_forward','pre_backward','post_backward','unshard','reshard',
                   'is_root','bind_sharded_parameters','_prefetch_parameter_groups',
                   'release_unsharded_storage','_release_unsharded_storage'):
        if getattr(getattr(module,method,None),'__func__',None) is not getattr(FsdpModule,method):
            raise RuntimeError(f'expert MFSDP method differs from pinned lifecycle: {method}')
    if getattr(context.finish_grad_sync,'__func__',None) is not FsdpContext.finish_grad_sync:
        raise RuntimeError('MFSDP finish_grad_sync differs from pinned lifecycle')
    if not module._parameter_groups or type(module.num_parameter_elements) is not int:
        raise RuntimeError('empty or unsupported expert parameter groups')
    if not 0<module.num_parameter_elements<=MAX_ELEMENTS:
        raise RuntimeError('selected expert unit exceeds safe diagnostic size cap')
    if not callable(getattr(optimizer,'step',None)):
        raise RuntimeError('optimizer step unavailable')
    descriptors=[];buffer_bytes=0
    for group in module._parameter_groups:
        mesh=group.mesh.mesh.tolist()
        if (not isinstance(group,FsdpParameterGroup) or group.dtype!=torch.bfloat16
                or not isinstance(group.model_weight,DBuffer)
                or not isinstance(group._unsharded_model_weight,DBuffer)
                or group.model_weight.dtype!=torch.bfloat16
                or group._unsharded_model_weight.dtype!=torch.bfloat16
                or group._model_weight_is_stale or group._unsharded_model_weight.is_allocated
                or not group.requires_grad or mesh!=[rank%8,rank%8+8]
                or len(group.model_weight.placements)!=1
                or not group.model_weight.placements[0].is_shard()
                or group._unsharded_model_weight.is_alias_of(group.model_weight)
                or _event_names(group)):
            raise RuntimeError('requires fresh BF16 EDP2-sharded expert weights')
        for method in ('unshard_parameters','release_unsharded_storage','_allgather_model_weight',
                       'wait_for_unshard','bind_sharded_parameters','bind_unsharded_parameters'):
            if getattr(getattr(group,method,None),'__func__',None) is not getattr(FsdpParameterGroup,method):
                raise RuntimeError(f'expert weight group method differs from pinned lifecycle: {method}')
        local_buffer=group._unsharded_model_weight.local_buffer
        if not isinstance(local_buffer,torch.Tensor) or local_buffer.dtype!=torch.bfloat16:
            raise RuntimeError('invalid gathered DBuffer tensor')
        group_bytes=local_buffer.numel()*local_buffer.element_size()
        if group_bytes<=0:
            raise RuntimeError('empty gathered DBuffer tensor')
        buffer_bytes+=group_bytes
        if buffer_bytes>MAX_GATHER_BUFFER_BYTES:
            raise RuntimeError('selected expert gathered DBuffer exceeds diagnostic byte cap')
        descriptors.append({'dtype':str(group.dtype),'mesh_size':len(mesh),
                            'parameters':len(group.fsdp_parameters),'gather_buffer_bytes':group_bytes})
    _assert_clean(module)
    return module,context,{'name':name,'elements':module.num_parameter_elements,'lifecycle_sha256':lifecycle,
                           'groups':descriptors,'gathered_bf16_bytes':2*module.num_parameter_elements,
                           'gather_buffer_bytes':buffer_bytes}


def install_expert_residency(wrapped,optimizer,*,mode,layer,rank,world_size,out,inspect=_inspect_adapter):
    """Collectively install one unit or abort every WORLD rank before training."""
    controller=None;error=None;metadata=None
    try:
        if mode not in ('observe','hold') or type(layer) is not int or not 0<=layer<48:
            raise ValueError('invalid residency mode/layer')
        output=Path(out).resolve()
        if not output.is_relative_to(Path('/tmp').resolve()):raise ValueError('local /tmp diagnostic required')
        module,context,metadata=inspect(wrapped,optimizer,layer,rank=rank,world_size=world_size)
        if any(name in vars(obj) for obj,name in [(module,'reshard'),(context,'finish_grad_sync'),(optimizer,'step')]):
            raise RuntimeError('incompatible existing FSDP or optimizer override')
        if any(any(name in vars(group) for name in ('_allgather_model_weight','unshard_parameters'))
               for group in module._parameter_groups):
            raise RuntimeError('incompatible existing allgather instrumentation')
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    records=[None]*world_size
    dist.all_gather_object(records,{'rank':rank,'mode':mode,'layer':layer,'metadata':metadata,'error':error})
    if (any(not isinstance(row,dict) or row.get('error') for row in records)
            or [row.get('rank') for row in records]!=list(range(world_size))
            or any((row.get('mode'),row.get('layer'),row.get('metadata'))!=(mode,layer,metadata) for row in records)):
        raise RuntimeError(f'expert residency WORLD preflight failed: {records}')
    try:
        controller=ResidencyController(module,context,optimizer,mode=mode,layer=layer,rank=rank,out=out)
        controller.install()
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        if controller is not None:controller.undo()
    installs=[None]*world_size
    dist.all_gather_object(installs,error)
    if any(installs):
        if controller is not None:controller.undo()
        raise RuntimeError(f'expert residency WORLD install failed: {installs}')
    return controller


def agree_diagnostic_residency(environ, *, rank, world_size):
    """All diagnostic ranks participate even when disabled, avoiding mixed-mode hangs."""
    try:option=parse_residency(environ.get(ENV));error=None
    except Exception as exc:option=None;error=f'{type(exc).__name__}: {exc}'
    records=[None]*world_size
    dist.all_gather_object(records,{'rank':rank,'option':option,'error':error})
    if (any(not isinstance(row,dict) or row.get('error') for row in records)
            or [row.get('rank') for row in records]!=list(range(world_size))
            or any(row.get('option')!=option for row in records)):
        raise RuntimeError(f'expert residency mode differs across WORLD: {records}')
    return option
