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
from qwen_sft.megatron.flash_next.three_k_qsa_model_observer import (ThreeKQSAModelObserver,
    preflight_observed_model,preflight_observed_update)
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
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


def _validate(callback,session,research,comparison_check,observer,diagnostic,config,callbacks,callbacks_module):
    if (not isinstance(diagnostic,MemoryDiagnostic) or type(callback) is not callbacks_module.ActionTrainCallback
            or not isinstance(session,NoSaveReplaySession) or session._closed
            or not isinstance(session.loader,ThreeKNoSaveLoader) or type(research) is not ThreeKResearchBinding
            or type(observer) is not ThreeKQSAModelObserver or observer._loader is not session.loader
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
            or research.qsa_mode not in ('native_unmodified','packed_shortcut')
            or research.qsa_mode!=('packed_shortcut' if os.environ.get('QWEN_FLASH_QSA_PACKED_SHORTCUT','0')=='1' else 'native_unmodified')
            or os.environ.get('QWEN_FLASH_QSA_PACKED_SHORTCUT','0') not in ('0','1')
            or type(research.qsa_dense_implicit) is not bool
            or os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT','0') not in ('0','1')
            or research.qsa_dense_implicit!=(os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT','0')=='1')
            or research.node_plan_id!=plan_identity(loader._binding,loader.dp_rank//8)
            or type(comparison_check) is not SameDataLedger or not comparison_check.accepts(research)
            or type(diagnostic.stop_step) is not int or diagnostic.stop_step!=research.steps):
        raise ValueError('research identity rejected')
    p,train=settings.parallel,settings.train
    if ((p.tp,p.pp,p.cp,p.ep,p.etp)!=(1,1,1,8,1) or not p.megatron_fsdp or p.megatron_fsdp_version!=2
            or train.precision!='bf16' or train.fp8 is not None or train.fp8_param
            or not dist.is_initialized() or dist.get_world_size()!=16 or session.dp_group is not dist.group.WORLD
            or dist.get_world_size(session.dp_group)!=16
            or dist.get_rank(session.dp_group)!=dist.get_rank() or loader.dp_rank!=dist.get_rank() or loader.dp_size!=16):
        raise ValueError('research topology rejected')
    _validate_native_callback_binding(callback,callbacks_module)
    diagnostic.validate_runtime(config,callbacks)


class _CheckedObserver:
    """Recheck live model identity and bound QSA mode before each forward."""
    def __init__(self,observer,research,context):
        self.observer,self.research,self.context=observer,research,context
    def observe(self):
        models=self.context.model
        if (type(models) not in (list,tuple) or len(models)!=1 or not isinstance(models[0],torch.nn.Module)
                or not any(module is self.observer._model for module in models[0].modules())):
            raise ValueError('wrapped model does not retain observed model')
        observed=self.observer.observe()
        if (observed.packed_shortcut != (self.research.qsa_mode=='packed_shortcut')
                or observed.implicit_dense!=self.research.qsa_dense_implicit
                or observed.physical_tokens!=self.research.physical):
            raise ValueError('live QSA mode differs from research identity')
        return observed


def _preflight_aprime(session,observer):
    """Match B's WORLD model+batch votes using the actual four A-prime packs."""
    preflight_observed_model(session,observer,device=session.buffer.device)
    failed=False
    try:
        buffer,loader=session.buffer,session.loader
        if (session._closed or session.dp_group is not dist.group.WORLD or buffer.loader is not loader
                or buffer.global_counts is None or buffer.cursor!=0 or buffer.accumulation!=4
                or loader.variant!='A_prime' or loader.grad_accumulation!=4 or loader.physical!=2048
                or len(buffer.batches)!=4):raise ValueError('invalid staged A-prime')
        for batch in buffer.batches:
            if (batch.input_ids.shape!=(1,2048) or not batch.segment_lengths
                    or any(type(n) is not int or not 0<n<=2048 for n in batch.segment_lengths)
                    or batch.pixel_values.numel()==0 or batch.image_grid_thw.numel()==0
                    or batch.image_grid_thw.ndim!=2 or batch.image_grid_thw.shape[1]!=3
                    or not bool((batch.image_grid_thw>0).all())):raise ValueError('invalid staged A-prime')
            batch_loss_counts(batch)
    except Exception:failed=True
    try:accepted=session._agree(failed)
    except Exception:
        session.abort();raise RuntimeError('A-prime WORLD preflight failed') from None
    if failed or not accepted:
        session.abort();raise RuntimeError('A-prime WORLD preflight rejected')


class ThreeKResearchBridge(_ResearchBridge):
    def __init__(self,session,callback,callback_module,observer,research):
        super().__init__(session,callback,callback_module)
        self._qsa_observer,self._qsa_research=observer,research
    def start(self,callback,context):
        value=super().start(callback,context)
        mode=os.environ.get('QWEN_THREE_K_TOKEN_DP_PREWARM','0')
        if mode not in ('0','1'):raise ValueError('token DP prewarm mode rejected')
        if mode=='1':
            from tools.flash_next_stage4_token_dp_prewarm import prewarm_token_dp
            prewarm_token_dp(callback)
        return value
    def begin_step(self,callback,context):
        result=super().begin_step(callback,context)
        checked=_CheckedObserver(self._qsa_observer,self._qsa_research,context)
        try:
            if self.session.loader.variant=='B':
                preflight_observed_update(self.session,checked,device=self.session.buffer.device)
            else:
                _preflight_aprime(self.session,checked)
        except Exception:
            self._abort();raise RuntimeError('QSA WORLD preflight rejected; no retry') from None
        return result


@contextmanager
def three_k_callback_scope(callback,session,research,*,comparison_check,observer,diagnostic,config,callbacks,training,dcp,callbacks_module):
    """Coordinate admission and cleanup; first-update repetition stays explicit."""
    local_error=False
    try:_validate(callback,session,research,comparison_check,observer,diagnostic,config,callbacks,callbacks_module)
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
        bridge=ThreeKResearchBridge(session,callback,callbacks_module,observer,research)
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
