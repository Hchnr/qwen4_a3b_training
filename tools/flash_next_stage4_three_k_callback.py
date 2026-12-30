"""Guarded 3K/2K no-save callback scope for fresh in-memory research.

Not a trainer or admission to run. The caller must independently bind the
actual model/data/runtime and compare cross-arm identities, then provide a
bounded WORLD group and external supervisor. Broken ranks cannot be rolled
back; no resume is permitted. Known save entry points are blocked only within
this scope, not arbitrary external APIs.
"""
from contextlib import ExitStack,contextmanager
import os
import torch
import torch.distributed as dist
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic,forbid_checkpoint_publication
from tools.flash_next_stage4_callback import _ResearchBridge,_validate_native_callback_binding
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession
from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader,source_settings_for_3k_variant
from tools.flash_next_stage4_three_k_launch_binding import ThreeKResearchBinding,SameDataLedger,plan_identity


def _vote(failed):
    if not dist.is_initialized() or dist.get_world_size()!=16:
        raise RuntimeError('research WORLD unavailable')
    backend=dist.get_backend()
    if backend=='gloo':device=torch.device('cpu')
    elif backend=='nccl':device=torch.device('cuda',torch.cuda.current_device())
    else:raise RuntimeError('research backend rejected')
    value=torch.tensor([int(failed)],dtype=torch.int64,device=device)
    dist.all_reduce(value,op=dist.ReduceOp.SUM)
    return value.item()==0


def _validate(callback,session,research,comparison_check,diagnostic,config,callbacks,callbacks_module):
    if (not isinstance(diagnostic,MemoryDiagnostic) or type(callback) is not callbacks_module.ActionTrainCallback
            or not isinstance(session,NoSaveReplaySession) or session._closed
            or not isinstance(session.loader,ThreeKNoSaveLoader) or type(research) is not ThreeKResearchBinding
            or getattr(callback,'_no_save_research_bridge',None) is not None or callback.resume_iteration is not None
            or not callback.memory_diagnostic or type(callbacks) is not list or len(callbacks)!=1
            or callbacks[0] is not callback
            or callback.runtime.loader is not session.loader or callback.runtime.update_buffer is not session.buffer
            or callback.text_only or callback.router_metrics_interval!=1 or callback.flash_mfu_interval!=1
            or callback.loss_reports is None or callback.auxiliary_reports is None
            or (callback.telemetry is not None and callback.telemetry.enabled)
            or not callback.expect_frozen_engram or not callback.expect_cpu_shard_optimizer):
        raise ValueError('research scope rejected')
    loader=session.loader
    settings=config.data.dataset.settings
    expected_source=source_settings_for_3k_variant(settings,loader.variant)
    if (expected_source!=loader._source_settings or research.rank!=loader.dp_rank or research.variant!=loader.variant
            or research.physical!=loader.physical or research.steps!=loader._max_updates
            or research.qsa_mode!='native_unmodified' or type(research.qsa_dense_implicit) is not bool
            or os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT','0') not in ('0','1')
            or research.qsa_dense_implicit!=(os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT','0')=='1')
            or research.node_plan_id!=plan_identity(loader._binding,loader.dp_rank//8)
            or type(comparison_check) is not SameDataLedger or not comparison_check.accepts(research)
            or type(diagnostic.stop_step) is not int or diagnostic.stop_step!=research.steps):
        raise ValueError('research identity rejected')
    p,train=settings.parallel,settings.train
    if ((p.tp,p.pp,p.cp,p.ep,p.etp)!=(1,1,1,8,1) or not p.megatron_fsdp or p.megatron_fsdp_version!=2
            or train.precision!='bf16' or train.fp8 is not None or train.fp8_param
            or not dist.is_initialized() or dist.get_world_size()!=16 or dist.get_world_size(session.dp_group)!=16
            or dist.get_rank(session.dp_group)!=dist.get_rank() or loader.dp_rank!=dist.get_rank() or loader.dp_size!=16):
        raise ValueError('research topology rejected')
    _validate_native_callback_binding(callback,callbacks_module)
    diagnostic.validate_runtime(config,callbacks)


@contextmanager
def three_k_callback_scope(callback,session,research,*,comparison_check,diagnostic,config,callbacks,training,dcp,callbacks_module):
    """Coordinate admission and cleanup; first-update repetition stays explicit."""
    local_error=False
    try:_validate(callback,session,research,comparison_check,diagnostic,config,callbacks,callbacks_module)
    except Exception:local_error=True
    try:
        accepted=_vote(local_error)
        if local_error or not accepted:raise RuntimeError('peer rejected research scope')
    except Exception:
        if isinstance(session,NoSaveReplaySession):session.abort()
        raise RuntimeError('research scope rejected on WORLD') from None
    stack=ExitStack()
    try:
        try:stack.enter_context(forbid_checkpoint_publication(training,dcp,callbacks_module))
        except Exception:local_error=True
        accepted=_vote(local_error)
        if local_error or not accepted:raise RuntimeError('peer rejected no-save scope')
        bridge=_ResearchBridge(session,callback,callbacks_module)
        bridge._enforce_cuda_synchronize=True
        callback._no_save_research_bridge=bridge
        try:
            yield bridge
            local_error=(session.loader.iteration!=research.steps or not bridge._clock_finished
                         or len(bridge._clock_records)!=research.steps or not comparison_check.accepts(research))
            accepted=_vote(local_error)
            if local_error or not accepted:raise RuntimeError('research run is incomplete')
            try:comparison_check._complete(research);local_error=False
            except Exception:local_error=True
            accepted=_vote(local_error)
            if local_error or not accepted:raise RuntimeError('research comparison commit failed')
        finally:
            bridge.active=False
            if getattr(callback,'_no_save_research_bridge',None) is bridge:del callback._no_save_research_bridge
    except BaseException:
        if type(comparison_check) is SameDataLedger:comparison_check._poison()
        raise
    finally:
        try:stack.close()
        finally:session.abort()
