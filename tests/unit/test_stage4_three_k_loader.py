from dataclasses import replace
from types import SimpleNamespace
import pickle
import threading
import unittest
from unittest.mock import patch
import torch
from qwen_sft.config import load_run_settings
from test_stage4_fresh_loader import Base
from test_stage4_callback_bridge import fetch
from test_stage4_three_k_binding import fixture
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession
from tools.flash_next_stage4_three_k_binding import bind_occurrences
from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader,audit_binding,source_settings_for_3k_variant,_cache_observer


class LoaderTest(unittest.TestCase):
    def test_cache_membership_is_observed_not_asserted_as_hit(self):
        cache={(1,2,0):object()};cache_lock=threading.Lock();data=SimpleNamespace(fetch_cache=True,mode='fixed')
        def fetcher(candidate):
            with cache_lock:
                return cache.get((candidate.source,candidate.index,candidate.epoch)) if data.fetch_cache else None
        observe=_cache_observer(SimpleNamespace(fetch=fetcher))
        self.assertTrue(observe(SimpleNamespace(candidate=SimpleNamespace(source=1,index=2,epoch=0))))
        self.assertFalse(observe(SimpleNamespace(candidate=SimpleNamespace(source=1,index=3,epoch=0))))
        self.assertIsNone(_cache_observer(SimpleNamespace())(None))
    def test_source_config_identical_across_arms(self):
        a=load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
        b=replace(a,sft=replace(a.sft,pack_token_budget=3072),train=replace(a.train,global_batch_size=32))
        self.assertEqual(source_settings_for_3k_variant(a,'A_prime'),source_settings_for_3k_variant(b,'B'))
        with self.assertRaises(ValueError):source_settings_for_3k_variant(a,'B')

    def test_repeated_same_source_and_update_ce_mtp_qsa(self):
        captures,cert,proof=fixture(); binding=bind_occurrences(captures,cert,proof)
        arms=[]
        for variant,ga,physical in (('A_prime',4,2048),('B',2,3072)):
            base=Base();settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=False)); visits=[]; vectors=[]; metrics=[]
            def retrieve(occurrence,*args):
                row=occurrence['sample'];visits.append((occurrence['origin_rank'],row['global_id'],row['index']))
                return SimpleNamespace(batch=fetch(None))
            with patch('tools.flash_next_stage4_three_k_loader.validate_project_action58_binding'), \
                 patch('tools.flash_next_stage4_real_data_audit.check_occurrence',side_effect=retrieve), \
                 patch('qwen_sft.data.action58._batch_trace',return_value={'sequence_length':400}), \
                 patch('tools.flash_next_stage4_no_save_replay._validated_reduction_device',return_value=torch.device('cpu')):
                loader=ThreeKNoSaveLoader(binding,variant=variant,base_loader=base,runtime=None,
                    source_settings=settings,precompute_mrope=False,max_updates=60)
                session=NoSaveReplaySession(loader);session.check_no_save_start(0,no_save=True)
                for iteration in range(60):
                    counts=session.begin_update();vectors.append((counts.ce,counts.mtp,counts.qsa))
                    cost=loader.staging_metrics();metrics.append(cost)
                    self.assertEqual(cost['cache_unknown_before_fetch'],cost['fetch_calls'])
                    self.assertGreaterEqual(cost['process_read_bytes_delta'],0)
                    self.assertGreaterEqual(cost['staging_total_ns'],cost['fetch_verify_ns']+cost['tensor_hash_ns']+cost['collate_verify_ns'])
                    self.assertTrue(all(next(session).input_ids.shape==(1,physical) for _ in range(ga)))
                    session.commit(optimizer_succeeded=True)
                self.assertEqual(loader.iteration,60)
                with self.assertRaises(StopIteration):next(loader)
                with self.assertRaises(RuntimeError):pickle.dumps(loader)
                session.close()
            self.assertTrue(base._closed)
            width=len(visits)//60
            self.assertTrue(all(visits[step*width:(step+1)*width]==visits[:width] for step in range(60)))
            arms.append((visits,vectors,[cost['fetch_calls'] for cost in metrics]))
        self.assertEqual(*arms)

    def test_invalid_binding_and_fetch_abort(self):
        captures,cert,proof=fixture();binding=bind_occurrences(captures,cert,proof)
        altered=replace(binding,b=(tuple(reversed(binding.b[0])),*binding.b[1:]))
        with self.assertRaises(ValueError):audit_binding(altered,0)
        base=Base();settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=False))
        with patch('tools.flash_next_stage4_three_k_loader.validate_project_action58_binding'), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence',side_effect=ValueError('private')):
            loader=ThreeKNoSaveLoader(binding,variant='B',base_loader=base,runtime=None,
                    source_settings=settings,precompute_mrope=False,max_updates=1)
            with self.assertRaisesRegex(RuntimeError,'private replay fetch or collation failed'):next(loader)
            self.assertTrue(base._closed)
            with self.assertRaises(RuntimeError):next(loader)

    def test_rehashed_tensor_mismatch_aborts(self):
        captures,cert,proof=fixture();binding=bind_occurrences(captures,cert,proof)
        base=Base();settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=False))
        with patch('tools.flash_next_stage4_three_k_loader.validate_project_action58_binding'), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence',return_value=SimpleNamespace(batch=fetch(None))), \
             patch('qwen_sft.data.action58._batch_trace',return_value={'sequence_length':401}):
            loader=ThreeKNoSaveLoader(binding,variant='B',base_loader=base,runtime=None,
                    source_settings=settings,precompute_mrope=False,max_updates=1)
            with self.assertRaisesRegex(RuntimeError,'private replay fetch or collation failed'):next(loader)
            self.assertTrue(base._closed)

if __name__=='__main__':unittest.main()
