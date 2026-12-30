"""Fresh no-save loader contracts, synthetic CPU data and local collectives."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import pickle
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage4_callback_bridge import fetch
from test_stage4_fresh_plan import sources
from qwen_sft.config import load_run_settings
from tools.flash_next_stage4_fresh_plan import build_fresh_node
from tools.flash_next_stage4_fresh_loader import FreshNoSaveLoader, source_settings_for_variant
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession


class Base:
    def __init__(self):
        self.dp_rank, self._started, self._closed, self.pending = 0, False, False, ()
        self._sharders, self._workers, self.schedule = {}, (), SimpleNamespace(seed=0)
    def abort(self):
        self._closed = True


class FreshLoaderTest(TestCase):
    def test_same_ga4_source_derived_for_all_arms(self):
        a = load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
        b = replace(a, train=replace(a.train, global_batch_size=48))
        self.assertEqual(source_settings_for_variant(a, 'A'), source_settings_for_variant(b, 'B'))
        with self.assertRaises(ValueError):
            source_settings_for_variant(a, 'B')

    def test_actual_session_stages_and_commits_fresh_variants(self):
        for variant, ga in (('A', 4), ('A_prime', 4), ('B', 3)):
            with self.subTest(variant=variant):
                plan = build_fresh_node(sources(), node=0, iteration=1)
                base = Base()
                settings = SimpleNamespace(data=SimpleNamespace(precompute_mrope=False))
                with patch('tools.flash_next_stage4_fresh_loader.validate_project_action58_binding', return_value=True), \
                     patch('tools.flash_next_stage4_real_data_audit.check_occurrence',
                           side_effect=lambda *_args: SimpleNamespace(batch=fetch(None))), \
                     patch('tools.flash_next_stage4_no_save_replay._validated_reduction_device',
                           return_value=torch.device('cpu')):
                    loader = FreshNoSaveLoader(plan, variant=variant, base_loader=base, runtime=None,
                        source_settings=settings, precompute_mrope=False, max_updates=2)
                    session = NoSaveReplaySession(loader)
                    self.assertEqual(session.check_no_save_start(0, no_save=True), 0)
                    for step in range(2):
                        counts = session.begin_update()
                        self.assertGreater(counts.ce, 0)
                        batches = [next(session) for _ in range(ga)]
                        self.assertTrue(all(batch.input_ids.shape == (1, 2048) for batch in batches))
                        self.assertEqual(len(loader.pending), ga)
                        with self.assertRaises(RuntimeError):
                            loader.save_state()
                        session.commit(optimizer_succeeded=True)
                        self.assertEqual(loader.iteration, step + 1)
                    with self.assertRaises(StopIteration):
                        next(loader)
                    with self.assertRaises(RuntimeError):
                        pickle.dumps(loader)
                    session.close()
                    self.assertTrue(base._closed)

    def test_invalid_sample_aborts_without_exposing_private_error(self):
        plan = build_fresh_node(sources(), node=0, iteration=1)
        base = Base()
        settings = SimpleNamespace(data=SimpleNamespace(precompute_mrope=False))
        with patch('tools.flash_next_stage4_fresh_loader.validate_project_action58_binding', return_value=True), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence', side_effect=ValueError('private detail')), \
             patch('tools.flash_next_stage4_no_save_replay._validated_reduction_device', return_value=torch.device('cpu')):
            loader = FreshNoSaveLoader(plan, variant='B', base_loader=base, runtime=None,
                                       source_settings=settings, precompute_mrope=False, max_updates=1)
            session = NoSaveReplaySession(loader)
            with self.assertRaises(RuntimeError) as caught:
                session.begin_update()
            self.assertNotIn('private detail', str(caught.exception))
            self.assertTrue(session._closed and base._closed)
            self.assertEqual(loader.iteration, 0)


if __name__ == '__main__':
    main()
