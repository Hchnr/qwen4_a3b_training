"""Synthetic pre-wrap/provider adapter checks; no trainer or source data."""
from contextlib import contextmanager
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
from tools.flash_next_stage4_three_k_integration import ThreeKIntegration

class IntegrationTest(unittest.TestCase):
    def test_hook_provider_lifecycle_and_fail_closed_votes(self):
        class Dataset:pass
        class FakeLoader:
            iteration=0;pending=()
        def original(*args,**kwargs):pass
        modules={}
        for name in ('megatron','megatron.training','megatron.training.datasets'):
            module=ModuleType(name);module.__path__=[];modules[name]=module
        dataset_mod=ModuleType('megatron.training.datasets.base');dataset_mod.DATASET_PROVIDERS={Dataset:original}
        provider_mod=ModuleType('qwen_sft.megatron.provider');provider_mod.Action58DatasetConfig=Dataset;provider_mod.action58_provider=original
        modules['megatron.training.datasets.base']=dataset_mod;modules['qwen_sft.megatron.provider']=provider_mod
        runtime=SimpleNamespace(loader=None,update_buffer=None)
        dataset=Dataset();dataset._runtime=runtime;dataset.settings=object()
        config=SimpleNamespace(data=SimpleNamespace(dataset=dataset))
        callback=SimpleNamespace(runtime=runtime);events=[]
        @contextmanager
        def entry(**kwargs):
            events.append('enter');self.assertIs(kwargs['prewrap_model'],model)
            runtime.loader=FakeLoader();runtime.update_buffer=SimpleNamespace(loader=runtime.loader)
            try:yield callback,object(),object()
            finally:events.append('exit');runtime.loader=None;runtime.update_buffer=None
        model=object();group=object()
        native=SimpleNamespace(micro_batch_size=1,pg_collection=SimpleNamespace(dp=group))
        with patch.dict(sys.modules,modules), \
             patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=16), \
             patch('torch.distributed.get_rank',return_value=0), \
             patch('torch.distributed.get_backend',return_value='gloo'), \
             patch('torch.distributed.get_process_group_ranks',return_value=list(range(16))), \
             patch('torch.distributed.new_group',side_effect=['g0','g1']), \
             patch('tools.flash_next_stage4_three_k_integration._world_vote',side_effect=lambda failed:not failed), \
             patch('tools.flash_next_stage4_three_k_integration.ThreeKNoSaveLoader',FakeLoader), \
             patch('tools.flash_next_stage4_three_k_integration.source_settings_for_3k_variant',return_value=object()), \
             patch('tools.flash_next_stage4_three_k_integration.three_k_research_entry',side_effect=entry), \
             patch('qwen_sft.data.action58.build_action58_loader'):
            adapter=ThreeKIntegration(config=config,callback=callback,variant='B',ledger=object(),steps=1,
                manifest_factory=lambda _:None,verify_private_evidence=lambda *_:True,diagnostic=None,
                training=None,dcp=None,callbacks_module=None,on_progress=lambda *_:None)
            with adapter:
                self.assertIsNot(dataset_mod.DATASET_PROVIDERS[Dataset],original)
                with self.assertRaises(RuntimeError):adapter._provider([1,0,0],dataset,native_context=native)
                self.assertEqual(adapter.hook([model]),[model])
                self.assertIs(adapter._provider([1,0,0],dataset,native_context=native)[0],runtime.update_buffer)
                with self.assertRaises(RuntimeError):adapter._provider([1,1,0],dataset,native_context=native)
                with self.assertRaises(RuntimeError):adapter.hook([model])
            self.assertIs(dataset_mod.DATASET_PROVIDERS[Dataset],original)
            self.assertEqual(events,['enter','exit'])

if __name__=='__main__':unittest.main()
