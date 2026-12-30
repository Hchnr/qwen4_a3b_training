"""Static contract for the pinned code; this is not CUDA lifecycle proof."""
import ast
import hashlib
import os
from pathlib import Path

import pytest

from qwen_sft.megatron.flash_next.expert_residency import PINNED_LIFECYCLE_SHA256

DEFAULT=('/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/outputs/'
         'flash-next.bbCEKuZ4/meta/qwen4-kickoff-megatron')
ROOT=Path(os.environ.get('FLASH_PINNED_MEGATRON',DEFAULT))
PATHS={
 'fsdp_module':'megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/module.py',
 'parameter_group':'megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/parameter_group.py',
 'context':'megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/context.py',
 'dbuffer':'megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/dbuffer.py',
 'module_utils':'megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/module_utils.py',
 'schedule_policy':'megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/schedule_policy.py',
 'adapter':'megatron/core/distributed/fsdp/mcore_adapter_v2.py',
 'finalize':'megatron/core/distributed/finalize_model_grads.py',
 'schedule':'megatron/core/pipeline_parallel/schedules.py',
}


def source(key):
    path=ROOT/PATHS[key]
    if not path.is_file():pytest.skip(f'pinned Megatron source absent: {path}')
    return path.read_text()


def function(text,name,*,class_name=None):
    tree=ast.parse(text)
    if class_name is not None:
        tree=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==class_name)
    item=next(node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name==name)
    return ast.get_source_segment(text,item)


def test_pinned_files_match_runtime_fail_closed_hashes():
    for key in PATHS:
        assert hashlib.sha256(source(key).encode()).hexdigest()==PINNED_LIFECYCLE_SHA256[key]


def test_recompute_bf16_does_not_release_resident_storage():
    m=source('fsdp_module');g=source('parameter_group')
    post=function(m,'post_forward',class_name='FsdpModule')
    assert 'is_recomputing = self.phase is Phase.BACKWARD or is_in_backward()' in post
    assert 'self._release_unsharded_storage(rowwise_only=True)' in post and 'self.reshard()' in post
    release=function(m,'_release_unsharded_storage',class_name='FsdpModule')
    assert 'group for group in self._parameter_groups if group.is_rowwise_unsharded' in release
    rowwise=function(g,'is_rowwise_unsharded',class_name='FsdpParameterGroup')
    assert 'isinstance(buffer, DBuffer)' in rowwise and 'return False' in rowwise
    backward=function(m,'post_backward',class_name='FsdpModule')
    assert 'if self._has_delayed_weight_gradients:' in backward
    assert 'self.release_unsharded_storage()' in backward and 'self.reshard()' in backward


def test_cached_event_and_async_release_have_pinned_stream_order():
    m=source('fsdp_module');g=source('parameter_group');c=source('context')
    unshard=function(g,'unshard_parameters',class_name='FsdpParameterGroup')
    assert 'missing_phases = tuple(p for p in requested_phases if p not in self._unshard_events)' in unshard
    assert 'if not missing_phases:' in unshard and 'ready_phases = (Phase.FORWARD, Phase.BACKWARD)' in unshard
    assert 'self._unshard_events[ready_phase] = event' in unshard
    assert unshard.index('if not missing_phases:') < unshard.index('self.bind_unsharded_parameters()')
    release=function(g,'release_unsharded_storage',class_name='FsdpParameterGroup')
    assert 'self._unshard_events.clear()' in release and 'unsharded_model_weight.release_storage()' in release
    module_release=function(m,'_release_unsharded_storage',class_name='FsdpModule')
    assert 'allgather_stream.wait_stream(self.context.current_stream())' in module_release
    assert 'with torch.cuda.stream(allgather_stream):' in module_release
    gather=function(m,'unshard',class_name='FsdpModule')
    assert 'with torch.cuda.stream(self.context.allgather_stream):' in gather
    forward=function(m,'pre_forward',class_name='FsdpModule')
    assert 'context.allgather_stream.wait_stream(context.current_stream())' in forward
    assert 'self._prefetch_parameter_groups(order, self._schedule_policy.forward_prefetch_size)' in forward
    sync=function(c,'finish_grad_sync',class_name='FsdpContext')
    assert 'for module in self._module_names:' in sync and 'module.reshard()' in sync
    # The project CPU optimizer transfers shards on the current stream and
    # explicitly synchronizes it; root pre_forward above orders the next
    # all-gather stream behind that stream. This is a source-level contract,
    # not a runtime CUDA event or hardware trace.
    optimizer=(Path(__file__).resolve().parents[2]/'src/qwen_sft/megatron/fsdp_optimizer.py').read_text()
    transfer=function(optimizer,'_transfer')
    wait=function(optimizer,'_wait_for_transfers',class_name='CPUShardAdamW')
    assert 'dst.copy_(src, non_blocking=asynchronous)' in transfer
    assert 'torch.cuda.current_stream(parameter.device).synchronize()' in wait
    d=source('dbuffer')
    allocated=function(d,'is_allocated',class_name='DBuffer')
    freed=function(d,'release_storage',class_name='DBuffer')
    assert 'local_buffer.untyped_storage().nbytes() > 0' in allocated
    assert 'self._resize_storage(0)' in freed


def test_nonpipeline_ga_and_last_step_finalize_are_pinned():
    schedule=function(source('schedule'),'forward_backward_no_pipelining')
    assert 'with no_sync_func():' in schedule and 'for i in range(num_microbatches - 1):' in schedule
    assert schedule.count('config.finalize_model_grads_func(')==1
    no_sync=function(source('adapter'),'no_sync',class_name='FullyShardedDataParallelV2')
    assert 'GradientFinalizationMode.REDUCE_INNER_ONLY' in no_sync
    finalize=function(source('finalize'),'finalize_model_grads')
    assert 'model_chunk.finish_grad_sync(' in finalize
