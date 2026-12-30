"""CPU-only synthetic Delivered source planning, never real user records."""
from dataclasses import replace
import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from qwen_sft.data.schedule import SourceSchedule
from qwen_sft.config import load_run_settings
from qwen_sft.assets import MEGATRON_REVISION
from qwen_sft.data.action58 import LoaderRuntime
from tools.flash_next_stage4_fresh_single_probe import partition_three

from qwen_sft.data.loader import Candidate, Delivered, TransactionalLoader
from tools.flash_next_stage4_fresh_plan import (FreshSourceCapture, assemble_fresh_node, audit_fresh_node,
    build_fresh_node, capture_fresh_action58_update, read_fresh_research_packs,
    rebuild_node_without_private_transport, validate_project_action58_binding, FreshPlanIssue)


def sources():
    rows = []
    for rank in range(8):
        for slot in range(4):
            samples = []
            for i in range(2):
                candidate = Candidate(slot * 2 + i, 0, 0, 0, 0, slot * 2 + i, 0)
                samples.append(Delivered(rank, candidate, 'synthetic', 0,
                    {'sequence_length': 400, 'vision_tokens': 100, 'supervised_tokens': 50,
                     'input_ids_hash': 'synthetic', 'labels_hash': 'synthetic', 'mask_hash': 'synthetic',
                     'pixels_hash': 'synthetic', 'grid': [[1, 1, 1]]}, (), 0))
            rows.append(Delivered(rank, replace(samples[0].candidate, global_id=slot), 'synthetic', 0,
                {'sequence_length': 800, 'vision_tokens': 200, 'physical_sequence_length': 2048,
                 'padding_tokens': 1248, 'supervised_tokens': 100}, (), 0, tuple(samples)))
    return tuple(rows)


class FreshPlanTest(unittest.TestCase):
    def test_exact_complete_occurrences_and_private_plan(self):
        plan = build_fresh_node(sources(), node=0, iteration=1)
        self.assertTrue(audit_fresh_node(plan))
        self.assertEqual(len(plan.source_packs), 32)
        self.assertEqual(len(plan.b), 8)
        self.assertTrue(all(len(x) == 3 for x in plan.b))
        self.assertTrue(all(len(x) == 4 for x in plan.aprime))
        self.assertNotIn('synthetic', repr(plan))
        with self.assertRaises(RuntimeError):
            pickle.dumps(plan)

    def test_duplicate_missing_tampered_order_and_geometry_reject(self):
        rows = sources()
        for bad in (rows[:-1], rows[:-1] + (rows[0],),
                    (replace(rows[0], trace={**rows[0].trace, 'padding_tokens': 1}),) + rows[1:]):
            with self.assertRaises(ValueError):
                build_fresh_node(bad, node=0, iteration=1)
        plan = build_fresh_node(rows, node=0, iteration=1)
        bad = list(plan.b)
        bad[0] = (bad[0][0], bad[0][0], bad[0][2])
        with self.assertRaises(ValueError):
            audit_fresh_node(replace(plan, b=tuple(bad)))
        bad = list(plan.aprime)
        bad[0] = tuple(reversed(bad[0]))
        with self.assertRaises(ValueError):
            audit_fresh_node(replace(plan, aprime=tuple(bad)))

    def test_eight_live_capture_assembly_and_variant_read(self):
        rows = sources()
        captures = [FreshSourceCapture(rank, rows[rank * 4:rank * 4 + 4], (('source', 'same'),))
                    for rank in range(8)]
        plan = assemble_fresh_node(captures, node=0)
        for rank in range(8):
            a = read_fresh_research_packs(plan, variant='A', rank=rank)
            ap = read_fresh_research_packs(plan, variant='A_prime', rank=rank)
            b = read_fresh_research_packs(plan, variant='B', rank=rank)
            self.assertEqual((len(a), len(ap), len(b)), (4, 4, 3))
            self.assertEqual([s for pack in ap for s in pack], [s for pack in b for s in pack])
        changed = list(captures)
        changed[2] = replace(changed[2], source_fingerprints=(('source', 'different'),))
        with self.assertRaises(ValueError):
            assemble_fresh_node(changed, node=0)
        with self.assertRaises(ValueError):
            assemble_fresh_node(captures[:-1] + [captures[0]], node=0)

    def test_single_rank_three_pack_partition_preserves_whole_order(self):
        original = [s for pack in sources()[:4] for s in pack.samples]
        groups = partition_three(sources()[:4])
        self.assertEqual(len(groups), 3)
        self.assertEqual([s for group in groups for s in group], original)
        self.assertTrue(all(len(group) <= 3 for group in groups))
        with self.assertRaises(ValueError):
            partition_three(sources()[:1])

    def test_project_provider_binding_matches_fixed_source_recipe(self):
        settings = load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
        schedule = SourceSchedule([1] * 58, seed=settings.data.seed, mode='fixed', fixed_sources=[27, 30, 52])
        def fetch(_candidate): pass
        def collate(_samples): pass
        fetch.__module__, fetch.__qualname__ = 'qwen_sft.data.action58', 'build_action58_loader.<locals>.fetch'
        collate.__module__, collate.__qualname__ = 'qwen_sft.data.action58', 'build_action58_loader.<locals>.collate'
        p = settings.parallel
        base = TransactionalLoader(schedule, {k: [(i, 1) for i in range(32)] for k in (27, 30, 52)},
            fetch, dp_rank=0, dp_size=16, grad_accumulation=4,
            fingerprints={'run': settings.fingerprint, 'manifest': settings.data.ordered_pairs_sha256,
                          'source_specs': 'a' * 64, 'episode_metadata': 'b' * 64,
                          'megatron': MEGATRON_REVISION, 'hf': settings.model.hf_revision},
            execution={k: getattr(p, k) for k in ('tp', 'pp', 'cp', 'ep', 'etp')},
            pack_token_budget=2048, collate=collate)
        runtime = LoaderRuntime(loader=base, readers=[object()])
        self.assertTrue(validate_project_action58_binding(base, runtime, settings))
        base._fingerprints['manifest'] = 'c' * 64
        with self.assertRaisesRegex(ValueError, 'source binding mismatch'):
            validate_project_action58_binding(base, runtime, settings)
        base.abort()

    def test_independent_node_rebuild_uses_same_provider_without_transfer(self):
        rows = sources()
        schedule = SourceSchedule([1], seed=0, mode='fixed', fixed_sources=[0])
        fingerprints = {key: 'synthetic' for key in
            ('run', 'manifest', 'source_specs', 'episode_metadata', 'megatron', 'hf')}
        fetch = lambda candidate: None
        collate = lambda samples: None
        base = TransactionalLoader(schedule, {0: [(i, 1) for i in range(32)]}, fetch,
            dp_rank=0, dp_size=16, grad_accumulation=4, fingerprints=fingerprints,
            logical_workers=[1], pack_token_budget=2048, collate=collate)
        seen = []
        def capture(peer, *, precompute_mrope):
            self.assertIs(peer.fetch, fetch)
            self.assertIs(peer.collate, collate)
            self.assertIs(peer.schedule, schedule)
            self.assertTrue(precompute_mrope)
            seen.append(peer.dp_rank)
            return FreshSourceCapture(peer.dp_rank, rows[peer.dp_rank * 4:peer.dp_rank * 4 + 4],
                                      tuple(sorted(fingerprints.items())))
        with patch('tools.flash_next_stage4_fresh_plan.capture_fresh_action58_update', capture), \
             patch('tools.flash_next_stage4_fresh_plan.validate_project_action58_binding', return_value=True):
            plan, metrics = rebuild_node_without_private_transport(base, runtime=None, settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=True)), precompute_mrope=True,
                max_prepare_seconds=60, max_capture_seconds=30, max_rss_bytes=8 << 30)
        self.assertEqual(seen, list(range(8)))
        self.assertEqual(len(metrics.capture_elapsed_ns), 8)
        self.assertTrue(audit_fresh_node(plan))
        self.assertFalse(base._started)
        with patch('tools.flash_next_stage4_fresh_plan._process_peak_rss_bytes', return_value=1024), \
             patch('tools.flash_next_stage4_fresh_plan.validate_project_action58_binding', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'preparation rejected'):
                rebuild_node_without_private_transport(base, runtime=None, settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=True)), precompute_mrope=True,
                    max_prepare_seconds=60, max_capture_seconds=30, max_rss_bytes=10)
        with patch('tools.flash_next_stage4_fresh_plan.capture_fresh_action58_update', capture), \
             patch('tools.flash_next_stage4_fresh_plan.validate_project_action58_binding', return_value=True), \
             patch('tools.flash_next_stage4_fresh_plan.time.monotonic_ns',
                   side_effect=(1, 2, 1_000_000_004)):
            with self.assertRaisesRegex(RuntimeError, 'preparation rejected'):
                rebuild_node_without_private_transport(base, runtime=None, settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=True)), precompute_mrope=True,
                    max_prepare_seconds=60, max_capture_seconds=0.1, max_rss_bytes=8 << 30)
        base.abort()
        with self.assertRaises(ValueError):
            rebuild_node_without_private_transport(base, runtime=None, settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=True)), precompute_mrope=True,
                max_prepare_seconds=60, max_capture_seconds=30, max_rss_bytes=8 << 30)

    def test_optional_milp_fallback_runs_only_after_unknown_and_propagates_failure(self):
        from tools.flash_next_stage4_milp_plan import MilpPlanUnknown
        rows = sources()
        schedule = SourceSchedule([1], seed=0, mode='fixed', fixed_sources=[0])
        fingerprints = {key: 'synthetic' for key in
            ('run', 'manifest', 'source_specs', 'episode_metadata', 'megatron', 'hf')}
        base = TransactionalLoader(schedule, {0: [(i, 1) for i in range(32)]}, lambda _c: None,
            dp_rank=0, dp_size=16, grad_accumulation=4, fingerprints=fingerprints,
            logical_workers=[1], pack_token_budget=2048, collate=lambda _s: None)
        valid = build_fresh_node(rows, node=0, iteration=1)
        def capture(peer, **_kwargs):
            return FreshSourceCapture(peer.dp_rank, rows[peer.dp_rank * 4:peer.dp_rank * 4 + 4],
                                      tuple(sorted(fingerprints.items())))
        events = []
        def progress(name, rank, elapsed, rss):
            events.append(name)
        settings = SimpleNamespace(data=SimpleNamespace(precompute_mrope=True))
        with patch('tools.flash_next_stage4_fresh_plan.capture_fresh_action58_update', capture), \
             patch('tools.flash_next_stage4_fresh_plan.validate_project_action58_binding', return_value=True), \
             patch('tools.flash_next_stage4_fresh_plan.assemble_fresh_node', side_effect=FreshPlanIssue('search_exhausted')), \
             patch('tools.flash_next_stage4_milp_plan.solve_fresh_node_milp', return_value=valid) as milp:
            result, _ = rebuild_node_without_private_transport(base, runtime=None, settings=settings,
                precompute_mrope=True, max_prepare_seconds=60, max_capture_seconds=30, max_rss_bytes=8 << 30,
                on_progress=progress, milp_fallback=True)
            self.assertIs(result, valid)
            self.assertEqual(milp.call_count, 1)
            self.assertEqual(events[-4:], ['plan_started', 'milp_started', 'milp_done', 'plan_done'])
        with patch('tools.flash_next_stage4_fresh_plan.capture_fresh_action58_update', capture), \
             patch('tools.flash_next_stage4_fresh_plan.validate_project_action58_binding', return_value=True), \
             patch('tools.flash_next_stage4_fresh_plan.assemble_fresh_node', side_effect=FreshPlanIssue('search_exhausted')), \
             patch('tools.flash_next_stage4_milp_plan.solve_fresh_node_milp',
                   side_effect=MilpPlanUnknown('solver_timeout_or_unproven')):
            with self.assertRaises(MilpPlanUnknown) as caught:
                rebuild_node_without_private_transport(base, runtime=None, settings=settings,
                    precompute_mrope=True, max_prepare_seconds=60, max_capture_seconds=30, max_rss_bytes=8 << 30,
                    milp_fallback=True)
            self.assertEqual(caught.exception.code, 'solver_timeout_or_unproven')
        base.abort()

    def test_real_loader_type_capture_rechecks_every_pack_and_aborts(self):
        rows = sources()[:4]
        loader = object.__new__(TransactionalLoader)
        loader.dp_size, loader.dp_rank, loader.grad_accumulation = 16, 0, 4
        loader.schedule = SimpleNamespace(mode='fixed', seed=0)
        loader.physical_workers = loader.prefetch_limit = loader._iteration = 0
        loader._pending, loader._started, loader._closed, loader.pack_token_budget = [], False, False, 2048
        loader._sharders, loader._workers = {}, ()
        loader._fingerprints = {key: 'synthetic' for key in
            ('run', 'manifest', 'source_specs', 'episode_metadata', 'megatron', 'hf')}
        tensor = torch.tensor([1])
        batch = SimpleNamespace(input_ids=tensor, labels=tensor, loss_mask=tensor, pixel_values=tensor,
            image_grid_thw=tensor, position_ids=tensor, lengths='synthetic', segment_lengths=(1,), padding_tokens=0)
        calls = []
        def next_batch(actual):
            actual._pending.append(rows[len(actual._pending)])
            return batch
        def occurrence(*_args):
            calls.append('occurrence')
            return SimpleNamespace(batch=batch)
        def source_check(*_args):
            calls.append('source')
        def packed(*_args, **_kwargs):
            calls.append('pack')
            return batch
        def abort(actual):
            actual._closed = True
        with patch.object(TransactionalLoader, '__next__', next_batch), \
             patch.object(TransactionalLoader, 'abort', abort), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence', occurrence), \
             patch('qwen_sft.data.action58._batch_trace', return_value=rows[0].samples[0].trace), \
             patch('tools.flash_next_stage4_real_data_audit.check_source_pack', source_check), \
             patch('tools.flash_next_stage4_real_data_audit.check_pack', packed):
            captured = capture_fresh_action58_update(loader, precompute_mrope=True)
        self.assertTrue(loader._closed)
        self.assertEqual((captured.rank, len(captured.records)), (0, 4))
        self.assertEqual((calls.count('occurrence'), calls.count('source'), calls.count('pack')), (8, 4, 4))
        with self.assertRaises(RuntimeError):
            pickle.dumps(captured)
        loader._pending, loader._started, loader._closed = [], False, False
        different = SimpleNamespace(**{**vars(batch), 'labels': torch.tensor([2])})
        with patch.object(TransactionalLoader, '__next__', next_batch), \
             patch.object(TransactionalLoader, 'abort', abort), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence', occurrence), \
             patch('qwen_sft.data.action58._batch_trace', return_value=rows[0].samples[0].trace), \
             patch('tools.flash_next_stage4_real_data_audit.check_source_pack', source_check), \
             patch('tools.flash_next_stage4_real_data_audit.check_pack', return_value=different):
            with self.assertRaisesRegex(RuntimeError, 'source capture rejected'):
                capture_fresh_action58_update(loader, precompute_mrope=True)
        self.assertTrue(loader._closed)
        loader._pending, loader._started, loader._closed = [], False, False
        bad_trace = {**rows[0].samples[0].trace, 'pixels_hash': 'mismatch'}
        with patch.object(TransactionalLoader, '__next__', next_batch), \
             patch.object(TransactionalLoader, 'abort', abort), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence', occurrence), \
             patch('qwen_sft.data.action58._batch_trace', return_value=bad_trace):
            with self.assertRaisesRegex(RuntimeError, 'source capture rejected'):
                capture_fresh_action58_update(loader, precompute_mrope=True)
        self.assertTrue(loader._closed)

    def test_insufficient_documents_and_invalid_source_are_rejected(self):
        rows = sources()
        singleton = tuple(replace(p,
            samples=(replace(p.samples[0], trace={**p.samples[0].trace, 'sequence_length': 1500}),),
            trace={**p.trace, 'sequence_length': 1500, 'vision_tokens': 100,
                   'padding_tokens': 548, 'supervised_tokens': 50}) for p in rows)
        with self.assertRaises(ValueError):
            build_fresh_node(singleton, node=0, iteration=1)
        with self.assertRaisesRegex(RuntimeError, 'source capture rejected'):
            capture_fresh_action58_update(object(), precompute_mrope=True)


if __name__ == '__main__':
    unittest.main()
