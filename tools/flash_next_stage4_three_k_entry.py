"""Opt-in composable 3K research entry; not a standalone launcher.

Call only after WORLD and node Gloo groups exist and after the caller creates
an Action58 source runtime from the normalized GA4/2K source settings. The
caller must independently verify model/code/data/runtime provenance, hold the
cross-arm private pipe receipts, guard both nodes and invoke the pinned trainer.
No production entry point imports this module. No metrics are declared complete.
"""
from contextlib import contextmanager
import torch.distributed as dist
from qwen_sft.megatron.flash_next.three_k_qsa_model_observer import create_world16_model_observer
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession
from tools.flash_next_stage4_three_k_callback import three_k_callback_scope
from tools.flash_next_stage4_three_k_launch_binding import (coordinate_three_k_plan_ids,
    validate_three_k_launcher_binding,SameDataLedger)
from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader,source_settings_for_3k_variant
from tools.flash_next_stage4_three_k_node_transport import _world_vote
from tools.flash_next_stage4_three_k_provider import prepare_three_k_binding
from tools.flash_next_stage4_safe_diagnostics import emit


def _phase(operation, phase):
    value=None;failed=False
    emit(phase)
    try:value=operation()
    except Exception as exc:emit(phase,exc);failed=True
    accepted=_world_vote(failed)
    if failed or not accepted:raise RuntimeError('research entry rejected on WORLD') from None
    return value


def _require_unwrapped_model(model):
    from qwen_sft.megatron.flash_next.vl_model import FlashNextVLModel
    if type(model) is not FlashNextVLModel:
        raise ValueError('requires the unwrapped Flash-Next model before FSDP')


@contextmanager
def three_k_research_entry(*,runtime,source_settings,train_settings,variant,node_group,dp_group,
        reduction_device,steps,ledger,manifest_factory,verify_private_evidence,callback_factory,
        diagnostic,config,training,dcp,callbacks_module,on_progress,prewrap_model):
    """Compose fresh provider, identity, no-save session and pinned callback.

    ``manifest_factory(node_plan_ids)`` must derive two dictionaries (declared,
    observed) and a node-identity digest from actual runtime evidence; the
    independent verifier must confirm that evidence. Neither identity nor
    private plan material may be logged. Any failed phase is voted across WORLD.
    ``prewrap_model`` must be the live unwrapped model before FSDP; the observer
    checks the same object remains inside the later training wrapper. The
    loader/session and runtime readers are closed on every exit.
    """
    if not dist.is_initialized() or dist.get_world_size()!=16:
        raise RuntimeError('research WORLD unavailable')
    base=runtime.loader;old_buffer=runtime.update_buffer;session=None;loader=None
    body_finished=False
    try:
        def preflight():
            if (type(steps) is not int or not 1<=steps<=60 or type(ledger) is not SameDataLedger
                    or not callable(manifest_factory) or not callable(verify_private_evidence)
                    or not callable(callback_factory) or source_settings_for_3k_variant(train_settings,variant)!=source_settings
                    or config.data.dataset.settings!=train_settings):
                raise ValueError('invalid research entry')
        _phase(preflight,'entry_preflight')
        emit('entry_binding')
        binding=prepare_three_k_binding(base,runtime,source_settings,node_group=node_group,on_progress=on_progress)
        emit('entry_plan_ids')
        node_plan_ids=coordinate_three_k_plan_ids(binding)
        def initialize():
            nonlocal loader,session
            loader=ThreeKNoSaveLoader(binding,variant=variant,base_loader=base,runtime=runtime,
                source_settings=source_settings,precompute_mrope=source_settings.data.precompute_mrope,max_updates=steps,
                accumulation=train_settings.gradient_accumulation(16))
            session=NoSaveReplaySession(loader,dp_group=dp_group,reduction_device=reduction_device)
            runtime.loader=loader;runtime.update_buffer=session.buffer
            return callback_factory(runtime)
        callback=_phase(initialize,'entry_loader')
        _phase(lambda:_require_unwrapped_model(prewrap_model),'entry_model')
        observer=_phase(lambda:create_world16_model_observer(prewrap_model,loader,device=session.buffer.device),'entry_observer')
        def identity_inputs():
            values=manifest_factory(node_plan_ids)
            if type(values) is not tuple or len(values)!=3:raise ValueError('invalid identity inputs')
            manifest,observed,node_identity=values
            if (type(manifest) is not dict or manifest.get('node_plan_ids')!=list(node_plan_ids)
                    or manifest.get('variant')!=variant or manifest.get('steps')!=steps):
                raise ValueError('identity differs from prepared data')
            return manifest,observed,node_identity
        manifest,observed,node_identity=_phase(identity_inputs,'entry_identity')
        rank=dist.get_rank()
        emit('entry_bound')
        research=validate_three_k_launcher_binding(manifest,observed,verify_private_evidence,binding,
                                                   local_rank=rank%8,node_identity=node_identity)
        emit('entry_callback')
        with three_k_callback_scope(callback,session,research,comparison_check=ledger,observer=observer,diagnostic=diagnostic,
                config=config,callbacks=[callback],training=training,dcp=dcp,callbacks_module=callbacks_module) as bridge:
            yield callback,session,bridge
        body_finished=True
    except Exception:
        raise RuntimeError('research entry failed; no retry or recovery') from None
    finally:
        cleanup_failed=False
        try:
            if session is not None:session.abort()
            elif base is not None:base.abort()
        except Exception:cleanup_failed=True
        try:
            runtime.loader=base;runtime.update_buffer=old_buffer
            runtime.close()
        except Exception:cleanup_failed=True
        # If a rank is already unwinding a training/collective failure, a new
        # WORLD operation can match a different collective on surviving ranks.
        # Leave peer termination to the external process-group supervisor.
        if body_finished:
            try:accepted=_world_vote(cleanup_failed)
            except Exception:accepted=False
            if cleanup_failed or not accepted:
                raise RuntimeError('research entry cleanup rejected on WORLD') from None
