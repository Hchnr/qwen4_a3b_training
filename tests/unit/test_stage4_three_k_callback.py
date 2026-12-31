"""Synthetic callback scope/geometry checks; no trainer or real samples."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from qwen_sft.config import load_run_settings
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from test_stage4_fresh_loader import Base
from test_stage4_callback_bridge import make,fetch,consume
from test_stage4_three_k_binding import fixture
from tools.flash_next_stage4_callback import _ResearchBridge
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession
from tools.flash_next_stage4_three_k_binding import bind_occurrences
from tools.flash_next_stage4_three_k_callback import three_k_callback_scope,ThreeKResearchBridge,_preflight_aprime
from qwen_sft.megatron.flash_next.three_k_qsa_admission import ThreeKQSAObserved
from tools.flash_next_stage4_three_k_launch_binding import ThreeKResearchBinding,SameDataLedger,plan_identity,manifest_from_runtime
from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader


def make_loader(variant,max_updates=1,accumulation=None):
    captures,cert,proof=fixture();binding=bind_occurrences(captures,cert,proof);base=Base()
    settings=load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    with patch('tools.flash_next_stage4_three_k_loader.validate_project_action58_binding'):
        loader=ThreeKNoSaveLoader(binding,variant=variant,base_loader=base,runtime=None,source_settings=settings,
                                   precompute_mrope=settings.data.precompute_mrope,max_updates=max_updates,
                                   accumulation=accumulation)
    with patch('tools.flash_next_stage4_no_save_replay._validated_reduction_device',return_value=torch.device('cpu')):
        session=NoSaveReplaySession(loader)
    return loader,session,settings


class ThreeKCallbackTest(unittest.TestCase):
    def test_live_observer_gate_runs_after_staging_and_before_return(self):
        for variant,physical in (('A_prime',2048),('B',3072)):
            loader,session,_=make_loader(variant)
            model=torch.nn.Module();callback=object();events=[]
            observer=SimpleNamespace(_model=model,observe=lambda:ThreeKQSAObserved(
                physical_tokens=physical,accumulation=loader.grad_accumulation))
            token=ThreeKResearchBinding(0,'a'*64,'b'*64,variant,physical,1,'c'*64)
            bridge=ThreeKResearchBridge(session,callback,object(),observer,token)
            def gate(_session,checked,**kwargs):
                self.assertEqual(checked.observe().physical_tokens,physical);events.append('gate')
            with patch.object(_ResearchBridge,'begin_step',side_effect=lambda *_:(events.append('stage') or 'counts')), \
                 patch('tools.flash_next_stage4_three_k_callback.preflight_observed_update',side_effect=gate), \
                 patch('tools.flash_next_stage4_three_k_callback._preflight_aprime',side_effect=gate):
                self.assertEqual(bridge.begin_step(callback,SimpleNamespace(model=[model])),'counts')
                self.assertEqual(events,['stage','gate'])
                with self.assertRaisesRegex(RuntimeError,'QSA WORLD preflight rejected'):
                    bridge.begin_step(callback,SimpleNamespace(model=[torch.nn.Module()]))
                self.assertTrue(session._closed)

    def test_aprime_staged_gate_rejects_bad_batch(self):
        loader,session,_=make_loader('A_prime')
        with patch('tools.flash_next_stage4_real_data_audit.check_occurrence',return_value=SimpleNamespace(batch=fetch(None))), \
             patch('qwen_sft.data.action58._batch_trace',return_value={'sequence_length':400}), \
             patch('tools.flash_next_stage4_three_k_callback.preflight_observed_model'):
            session.check_no_save_start(0,no_save=True);session.begin_update()
            _preflight_aprime(session,object())
            session.buffer.batches=session.buffer.batches[:-1]
            with self.assertRaisesRegex(RuntimeError,'preflight rejected'):_preflight_aprime(session,object())
            self.assertTrue(session._closed)
    def test_manifest_reads_live_loader_and_runtime_settings(self):
        loader,session,source=make_loader('B')
        loader._base._fingerprints={'manifest':'a'*64,'run':'b'*64}
        settings=replace(source,sft=replace(source.sft,pack_token_budget=3072),train=replace(source.train,global_batch_size=32))
        with patch('torch.distributed.get_world_size',return_value=16):
            value=manifest_from_runtime(settings,loader,['a'*64,'b'*64],steps=1,
                model_identity='c'*64,code_identity='d'*64,runtime_identity='e'*64,run_identity='f'*64)
            self.assertEqual((value['physical_seqlen'],value['grad_accumulation'],value['global_batch_size']),(3072,2,32))
            self.assertEqual(value['qsa_mode'],'native_unmodified')
            with self.assertRaises(ValueError):manifest_from_runtime(settings,loader,['a'*64,'b'*64],steps=2,
                model_identity='c'*64,code_identity='d'*64,runtime_identity='e'*64,run_identity='f'*64)
        session.close()
    def test_new_router_audit_uses_3k_not_old_2k(self):
        with TemporaryDirectory() as temp, patch('torch.distributed.get_rank',return_value=0), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence',return_value=SimpleNamespace(batch=fetch(None))), \
             patch('qwen_sft.data.action58._batch_trace',return_value={'sequence_length':400}):
            _,old,old_session,callback,_,context=make(temp)
            loader,session,_=make_loader('B')
            callback.runtime=SimpleNamespace(loader=loader,update_buffer=session.buffer)
            bridge=_ResearchBridge(session,callback,SimpleNamespace(_sample_tensor=lambda x:x))
            callback._no_save_research_bridge=bridge
            self.assertEqual(bridge.start(callback,context),0)
            bridge.begin_step(callback,context);consume(session,callback);bridge.end_step(callback,context)
            self.assertEqual(loader.iteration,1)
            self.assertEqual(len(callback.trace.read_text().splitlines()),2)
            first_trace=json.loads(callback.trace.read_text().splitlines()[0])
            self.assertEqual(first_trace['rank'],0)
            self.assertTrue(first_trace['samples'])
            cost=json.loads((Path(temp)/'research_staging_cost/rank_00000.jsonl').read_text())
            self.assertEqual(cost['fetch_calls'],8)
            self.assertEqual(cost['microbatches'],2)
            self.assertEqual(cost['cache_unknown_before_fetch'],8)
            self.assertGreaterEqual(cost['fetch_verify_ns']+cost['tensor_hash_ns']+cost['collate_verify_ns'],0)
            session.close();old_session.close()

    def test_scope_votes_and_rejects_peer_or_identity(self):
        with TemporaryDirectory() as temp:
            loader,session,source=make_loader('B')
            settings=replace(source,sft=replace(source.sft,pack_token_budget=3072),train=replace(source.train,global_batch_size=32))
            class Callback:pass
            callback=Callback();callback.runtime=SimpleNamespace(loader=loader,update_buffer=session.buffer)
            callback.resume_iteration=None;callback.memory_diagnostic=True;callback.text_only=False
            callback.router_metrics_interval=callback.flash_mfu_interval=1
            callback.loss_reports=[];callback.auxiliary_reports=[];callback.telemetry=None
            callback.expect_frozen_engram=callback.expect_cpu_shard_optimizer=True
            diagnostic=MemoryDiagnostic(output=Path(temp),init=Path(temp),proof=Path(temp),stop_step=1)
            config=SimpleNamespace(data=SimpleNamespace(dataset=SimpleNamespace(settings=settings)))
            original=lambda *_:None
            training=SimpleNamespace(**{name:original for name in ('save_checkpoint','save_checkpoint_and_time','save_grads','save_activations','save_tokens_per_expert','save_dgrads')})
            dcp=SimpleNamespace(save=original,save_state_dict=original)
            callbacks_module=SimpleNamespace(ActionTrainCallback=Callback,publish_completion=original)
            token=ThreeKResearchBinding(0,'a'*64,'b'*64,'B',3072,1,plan_identity(loader._binding,0))
            ledger=SameDataLedger()
            ledger._complete(ThreeKResearchBinding(0,'c'*64,'b'*64,'A_prime',2048,1,token.node_plan_id))
            class FakeObserver:
                def __init__(self,loaded):self._loader=loaded
            observer=FakeObserver(loader)
            with patch('torch.distributed.is_initialized',return_value=True), \
                 patch('torch.distributed.get_world_size',return_value=16), \
                 patch('torch.distributed.get_rank',return_value=0), \
                 patch('torch.distributed.get_backend',return_value='gloo'), \
                 patch('torch.distributed.all_reduce') as vote, \
                 patch('tools.flash_next_stage4_three_k_callback.ThreeKQSAModelObserver',FakeObserver), \
                 patch('tools.flash_next_stage4_three_k_callback._validate_native_callback_binding'), \
                 patch.object(MemoryDiagnostic,'validate_runtime'):
                with three_k_callback_scope(callback,session,token,comparison_check=ledger,observer=observer,diagnostic=diagnostic,
                        config=config,callbacks=[callback],training=training,dcp=dcp,callbacks_module=callbacks_module):
                    self.assertTrue(callback._no_save_research_bridge.active)
                    with self.assertRaises(RuntimeError):training.save_checkpoint()
                    callback._no_save_research_bridge._clock_finished=True
                    callback._no_save_research_bridge._clock_records=[{'iteration':1}]
                    loader._iteration=1
                self.assertEqual(vote.call_count,4);self.assertTrue(session._closed)
                self.assertIs(training.save_checkpoint,original)
            loader2,session2,source2=make_loader('B')
            callback.runtime=SimpleNamespace(loader=loader2,update_buffer=session2.buffer)
            bad=ThreeKResearchBinding(0,'a'*64,'b'*64,'B',3072,1,'0'*64)
            observer2=FakeObserver(loader2)
            with patch('torch.distributed.is_initialized',return_value=True), \
                 patch('torch.distributed.get_world_size',return_value=16), \
                 patch('torch.distributed.get_rank',return_value=0), \
                 patch('torch.distributed.get_backend',return_value='gloo'), \
                 patch('tools.flash_next_stage4_three_k_callback.ThreeKQSAModelObserver',FakeObserver), \
                 patch('torch.distributed.all_reduce') as vote:
                with self.assertRaisesRegex(RuntimeError,'rejected on WORLD'):
                    with three_k_callback_scope(callback,session2,bad,comparison_check=SameDataLedger(),observer=observer2,diagnostic=diagnostic,
                            config=config,callbacks=[callback],training=training,dcp=dcp,callbacks_module=callbacks_module):
                        self.fail('invalid identity accepted')
                self.assertEqual(vote.call_count,1);self.assertTrue(session2._closed)

if __name__=='__main__':unittest.main()
