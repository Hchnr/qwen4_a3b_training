"""Opt-in pre-wrap and dataset-provider adapter for 3K research entry.

No CLI, process launcher, admission, cross-arm pipe supervisor, or GPU run is
provided here. The caller owns bounded WORLD/group setup and independently
validated model/code/data/runtime evidence. Do not install in production.
"""
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from pathlib import Path
from unittest.mock import patch
import json
import os
import hashlib
import torch
import torch.distributed as dist
from tools.flash_next_stage4_real_data_audit import _readonly_metadata
from tools.flash_next_stage4_three_k_entry import three_k_research_entry
from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader,source_settings_for_3k_variant
from tools.flash_next_stage4_three_k_node_transport import _world_vote
from tools.flash_next_stage4_safe_diagnostics import emit


def _verified_init_hook(config,diagnostic):
    from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
    hooks=config.model.pre_wrap_hooks
    if type(hooks) is not list:raise ValueError('research hook list rejected')
    matches=[i for i,h in enumerate(hooks) if isinstance(h,partial) and h.func is prepare_flash_next_fsdp_model]
    if len(matches)!=1:raise ValueError('verified initialization hook required')
    index=matches[0];kwargs=hooks[index].keywords
    if (kwargs.get('require_verified_import') is not True or kwargs.get('verified_import_proof') is None
            or kwargs.get('init') is None or diagnostic is None
            or Path(kwargs['verified_import_proof']).resolve(strict=True)!=diagnostic.proof.resolve(strict=True)
            or Path(kwargs['init']).resolve(strict=True)!=diagnostic.init.resolve(strict=True)):
        raise ValueError('verified initialization proof differs')
    return hooks,index


class ThreeKIntegration:
    def __init__(self,*,config,callback,variant,ledger,steps,manifest_factory,verify_private_evidence,
                 diagnostic,training,dcp,callbacks_module,on_progress):
        self.config,self.callback,self.variant,self.ledger,self.steps=config,callback,variant,ledger,steps
        self.manifest_factory,self.verify_private_evidence=manifest_factory,verify_private_evidence
        self.diagnostic,self.training,self.dcp,self.callbacks_module=diagnostic,training,dcp,callbacks_module
        self.on_progress=on_progress
        self.runtime=config.data.dataset._runtime
        self.settings=config.data.dataset.settings
        self._stack=ExitStack();self._installed=False;self._ready=False;self._used=False
        self._hook_ref=self.hook;self._hooks=None;self._init_hook=None

    def __enter__(self):
        from megatron.training.datasets.base import DATASET_PROVIDERS
        from qwen_sft.megatron.provider import Action58DatasetConfig,action58_provider
        if (self._installed or DATASET_PROVIDERS.get(Action58DatasetConfig) is not action58_provider
                or self.runtime.loader is not None or self.runtime.update_buffer is not None
                or self.callback.runtime is not self.runtime):
            raise RuntimeError('research integration rejected')
        hooks,index=_verified_init_hook(self.config,self.diagnostic)
        self._hooks,self._init_hook=hooks,hooks[index]
        hooks.insert(index+1,self._hook_ref)
        def remove_hook():
            matches=[i for i,h in enumerate(hooks) if h is self._hook_ref]
            if len(matches)!=1:raise RuntimeError('research hook identity changed')
            hooks.pop(matches[0])
        self._stack.callback(remove_hook)
        try:self._stack.enter_context(patch.dict(DATASET_PROVIDERS,{Action58DatasetConfig:self._provider}))
        except Exception:
            self._stack.close()
            raise RuntimeError('research integration rejected') from None
        self._installed=True
        return self

    def hook(self,models):
        """Run immediately after verified initialization and before FSDP."""
        emit('prewrap_start')
        if not dist.is_initialized() or dist.get_world_size()!=16:
            raise RuntimeError('research WORLD unavailable')
        failed=(not self._installed or self._used or type(models) is not list or len(models)!=1
                or self._hooks is None or sum(h is self._init_hook for h in self._hooks)!=1
                or sum(h is self._hook_ref for h in self._hooks)!=1)
        if not failed:
            failed=self._hooks.index(self._hook_ref)!=self._hooks.index(self._init_hook)+1
        if not _world_vote(failed) or failed:
            raise RuntimeError('research pre-wrap hook rejected')
        self._used=True
        from qwen_sft.megatron.flash_next.phase_diagnostics import enabled,register_layers
        if enabled():
            remove=None;failed=False
            try:remove=register_layers(models[0])
            except Exception:failed=True
            if not _world_vote(failed) or failed:
                if remove is not None:remove()
                raise RuntimeError('phase layer registration rejected on WORLD')
            self._stack.callback(remove)
        from qwen_sft.data import windows
        from qwen_sft.data.action58 import build_action58_loader
        self._stack.enter_context(patch.object(windows,'load_episode_metadata',side_effect=_readonly_metadata))
        groups=[dist.new_group(ranks=list(range(i*8,(i+1)*8)),backend='gloo',timeout=timedelta(seconds=1800)) for i in range(2)]
        emit('groups_ready')
        rank=dist.get_rank();source_settings=None;failed=False
        try:source_settings=source_settings_for_3k_variant(self.settings,self.variant)
        except Exception as exc:emit('source_settings',exc);failed=True
        if not _world_vote(failed) or failed:
            raise RuntimeError('research source settings rejected')
        emit('source_loader')
        build_action58_loader(source_settings,self.runtime,dp_group=dist.group.WORLD)
        backend=dist.get_backend()
        if backend=='nccl':device=torch.device('cuda',torch.cuda.current_device())
        elif backend=='gloo':device=torch.device('cpu')
        else:raise RuntimeError('research backend rejected')
        self._stack.enter_context(three_k_research_entry(runtime=self.runtime,source_settings=source_settings,
            train_settings=self.settings,variant=self.variant,node_group=groups[rank//8],dp_group=dist.group.WORLD,
            reduction_device=device,steps=self.steps,ledger=self.ledger,manifest_factory=self.manifest_factory,
            verify_private_evidence=self.verify_private_evidence,callback_factory=lambda _:self.callback,
            diagnostic=self.diagnostic,config=self.config,training=self.training,dcp=self.dcp,
            callbacks_module=self.callbacks_module,on_progress=self.on_progress,prewrap_model=models[0]))
        owner_path=os.environ.get('QWEN_THREE_K_EXPERT_PLACEMENT')
        if owner_path is not None:
            # This hook runs after verified initial load and before FSDP/optimizer;
            # the surrounding no-save scope remains active through training.
            document=None;failed=False
            try:
                path=Path(owner_path)
                if (not path.is_absolute() or path.is_symlink() or path.resolve(strict=True)!=path
                        or not path.is_file() or path.stat().st_size>4*1024*1024):
                    raise ValueError('research placement path rejected')
                raw=path.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=os.environ.get('QWEN_THREE_K_EXPERT_PLACEMENT_SHA256'):
                    raise ValueError('research placement digest changed')
                document=json.loads(raw)
                from megatron.core import parallel_state
                from megatron.core import dist_checkpointing
                from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
                from megatron.training import checkpointing
                from qwen_sft.megatron.flash_next.memory_diagnostic import _no_checkpoint
                from tools.experimental.flash_next_static_owner_ep8 import ResearchNoSaveGuard,install_static_owner
                for module,name in ((self.training,'load_checkpoint'),(checkpointing,'load_checkpoint'),
                                    (self.dcp,'load'),(self.dcp,'load_state_dict'),(dist_checkpointing,'load')):
                    if not callable(getattr(module,name,None)):
                        raise ValueError('research checkpoint load guard unavailable')
                    self._stack.enter_context(patch.object(module,name,_no_checkpoint))
                guard=ResearchNoSaveGuard(callback=self.callback,training=self.training,dcp=self.dcp,
                    callbacks_module=self.callbacks_module,checkpointing=checkpointing,
                    dist_checkpointing=dist_checkpointing)
                guard.require_active()
                ep=parallel_state.get_expert_model_parallel_group()
                edp=parallel_state.get_expert_data_parallel_group()
            except Exception as exc:
                emit('expert_owner_preflight',exc);failed=True
            if not _world_vote(failed) or failed:
                raise RuntimeError('expert owner preflight rejected')
            emit('expert_owner_start')
            install_static_owner(models[0],document,ep_group=ep,edp_group=edp,
                dispatcher_type=MoEAlltoAllTokenDispatcher,checkpoint_guard=guard,
                no_save=True,fresh_no_optimizer=True)
            if device.type=='cuda':
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            emit('expert_owner_done')
        self._ready=True
        return models

    def _provider(self,sample_counts,dataset,*,native_context):
        emit('provider')
        failed=False
        try:
            from qwen_sft.megatron.provider import Action58DatasetConfig
            group=native_context.pg_collection.dp
            if (not self._ready or type(dataset) is not Action58DatasetConfig or dataset is not self.config.data.dataset
                    or dataset._runtime is not self.runtime or dataset.settings!=self.settings
                    or sample_counts[1:]!=[0,0] or native_context.micro_batch_size!=1
                    or group is None or dist.get_process_group_ranks(group)!=list(range(16))
                    or dist.get_rank(group)!=dist.get_rank()
                    or not isinstance(self.runtime.loader,ThreeKNoSaveLoader)
                    or self.runtime.update_buffer.loader is not self.runtime.loader
                    or self.runtime.loader.iteration!=0 or self.runtime.loader.pending):
                raise ValueError('research dataset provider rejected')
        except Exception as exc:
            emit('provider',exc)
            failed=True
        try:accepted=_world_vote(failed)
        except Exception:accepted=False
        if failed or not accepted:
            raise RuntimeError('research dataset provider rejected') from None
        return self.runtime.update_buffer,None,None

    def __exit__(self,exc_type,exc,tb):
        try:return self._stack.__exit__(exc_type,exc,tb)
        finally:self._ready=False;self._installed=False
