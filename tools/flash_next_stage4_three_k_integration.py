"""Opt-in pre-wrap and dataset-provider adapter for 3K research entry.

No CLI, process launcher, admission, cross-arm pipe supervisor, or GPU run is
provided here. The caller owns bounded WORLD/group setup and independently
validated model/code/data/runtime evidence. Do not install in production.
"""
from contextlib import ExitStack
from datetime import timedelta
from unittest.mock import patch
import torch
import torch.distributed as dist
from tools.flash_next_stage4_real_data_audit import _readonly_metadata
from tools.flash_next_stage4_three_k_entry import three_k_research_entry
from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader,source_settings_for_3k_variant
from tools.flash_next_stage4_three_k_node_transport import _world_vote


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

    def __enter__(self):
        from megatron.training.datasets.base import DATASET_PROVIDERS
        from qwen_sft.megatron.provider import Action58DatasetConfig,action58_provider
        if (self._installed or DATASET_PROVIDERS.get(Action58DatasetConfig) is not action58_provider
                or self.runtime.loader is not None or self.runtime.update_buffer is not None
                or self.callback.runtime is not self.runtime):
            raise RuntimeError('research integration rejected')
        self._stack.enter_context(patch.dict(DATASET_PROVIDERS,{Action58DatasetConfig:self._provider}))
        self._installed=True
        return self

    def hook(self,models):
        """Append after the pinned init/proof pre-wrap hook, before FSDP."""
        if not dist.is_initialized() or dist.get_world_size()!=16:
            raise RuntimeError('research WORLD unavailable')
        failed=not self._installed or self._used or type(models) is not list or len(models)!=1
        if not _world_vote(failed) or failed:
            raise RuntimeError('research pre-wrap hook rejected')
        self._used=True
        from qwen_sft.data import windows
        from qwen_sft.data.action58 import build_action58_loader
        self._stack.enter_context(patch.object(windows,'load_episode_metadata',side_effect=_readonly_metadata))
        groups=[dist.new_group(ranks=list(range(i*8,(i+1)*8)),backend='gloo',timeout=timedelta(seconds=1800)) for i in range(2)]
        rank=dist.get_rank();source_settings=None;failed=False
        try:source_settings=source_settings_for_3k_variant(self.settings,self.variant)
        except Exception:failed=True
        if not _world_vote(failed) or failed:
            raise RuntimeError('research source settings rejected')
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
        self._ready=True
        return models

    def _provider(self,sample_counts,dataset,*,native_context):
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
        except Exception:
            failed=True
        try:accepted=_world_vote(failed)
        except Exception:accepted=False
        if failed or not accepted:
            raise RuntimeError('research dataset provider rejected') from None
        return self.runtime.update_buffer,None,None

    def __exit__(self,exc_type,exc,tb):
        try:return self._stack.__exit__(exc_type,exc,tb)
        finally:self._ready=False;self._installed=False
