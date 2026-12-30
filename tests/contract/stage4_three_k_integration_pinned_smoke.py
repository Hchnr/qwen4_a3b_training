"""Pinned dataset registry and callback integration; synthetic CPU only."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import torch
from megatron.training.datasets.base import DATASET_PROVIDERS
from qwen_sft.config import load_run_settings
from qwen_sft.megatron.provider import Action58DatasetConfig,action58_provider
from qwen_sft.megatron.callbacks import ActionTrainCallback
from tools.flash_next_stage4_three_k_integration import ThreeKIntegration
from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader


def main():
    base=load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    settings=replace(base,sft=replace(base.sft,pack_token_budget=3072),train=replace(base.train,global_batch_size=32))
    dataset=Action58DatasetConfig(settings=settings);runtime=dataset._runtime
    init_hook=object();hooks=[init_hook]
    config=SimpleNamespace(data=SimpleNamespace(dataset=dataset),model=SimpleNamespace(pre_wrap_hooks=hooks));group=object()
    native=SimpleNamespace(micro_batch_size=1,pg_collection=SimpleNamespace(dp=group))
    with TemporaryDirectory() as temp:
        callback=ActionTrainCallback(runtime,Path(temp),None,loss_reports=[],auxiliary_reports=[],memory_diagnostic=True)
        @contextmanager
        def entry(**kwargs):
            loader=object.__new__(ThreeKNoSaveLoader);loader._iteration=0;loader._pending=[]
            runtime.loader=loader;runtime.update_buffer=SimpleNamespace(loader=loader)
            try:yield callback,object(),object()
            finally:runtime.loader=None;runtime.update_buffer=None
        with patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=16), \
             patch('torch.distributed.get_rank',return_value=0), \
             patch('torch.distributed.get_backend',return_value='gloo'), \
             patch('torch.distributed.get_process_group_ranks',return_value=list(range(16))), \
             patch('torch.distributed.new_group',side_effect=['g0','g1']), \
             patch('tools.flash_next_stage4_three_k_integration._world_vote',side_effect=lambda failed:not failed), \
             patch('tools.flash_next_stage4_three_k_integration._verified_init_hook',return_value=(hooks,0)), \
             patch('tools.flash_next_stage4_three_k_integration.three_k_research_entry',side_effect=entry), \
             patch('qwen_sft.data.action58.build_action58_loader'):
            adapter=ThreeKIntegration(config=config,callback=callback,variant='B',ledger=object(),steps=1,
                manifest_factory=lambda _:None,verify_private_evidence=lambda *_:True,diagnostic=None,
                training=None,dcp=None,callbacks_module=None,on_progress=lambda *_:None)
            assert DATASET_PROVIDERS[Action58DatasetConfig] is action58_provider
            with adapter:
                assert DATASET_PROVIDERS[Action58DatasetConfig]!=action58_provider
                assert hooks==[init_hook,adapter._hook_ref]
                model=torch.nn.Module();assert adapter.hook([model])==[model]
                assert adapter._provider([1,0,0],dataset,native_context=native)[0] is runtime.update_buffer
            assert DATASET_PROVIDERS[Action58DatasetConfig] is action58_provider
            assert hooks==[init_hook]
    print(json.dumps({'status':'PASS','scope':'pinned Action58 registry and native callback adapter synthetic CPU'}))

if __name__=='__main__':main()
