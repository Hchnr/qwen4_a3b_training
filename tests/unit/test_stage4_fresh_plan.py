"""CPU-only synthetic Delivered source planning, never real user records."""
from dataclasses import replace
import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from qwen_sft.data.loader import Candidate, Delivered, TransactionalLoader
from tools.flash_next_stage4_fresh_plan import (FreshSourceCapture, assemble_fresh_node, audit_fresh_node,
    build_fresh_node, capture_fresh_action58_update, read_fresh_research_packs)


def sources():
    rows = []
    for rank in range(8):
        for slot in range(4):
            samples = []
            for i in range(2):
                candidate = Candidate(slot * 2 + i, 0, 0, 0, 0, slot * 2 + i, 0)
                samples.append(Delivered(rank, candidate, 'synthetic', 0,
                    {'sequence_length': 400, 'vision_tokens': 100, 'supervised_tokens': 50}, (), 0))
            rows.append(Delivered(rank, replace(samples[0].candidate, global_id=slot), 'synthetic', 0,
                {'sequence_length': 800, 'vision_tokens': 200, 'physical_sequence_length': 2048,
                 'padding_tokens': 1248}, (), 0, tuple(samples)))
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
             patch('tools.flash_next_stage4_real_data_audit.check_source_pack', source_check), \
             patch('tools.flash_next_stage4_real_data_audit.check_pack', return_value=different):
            with self.assertRaisesRegex(RuntimeError, 'source capture rejected'):
                capture_fresh_action58_update(loader, precompute_mrope=True)
        self.assertTrue(loader._closed)

    def test_insufficient_documents_and_invalid_source_are_rejected(self):
        rows = sources()
        singleton = tuple(replace(p, samples=p.samples[:1], trace={**p.trace, 'sequence_length': 400,
                         'vision_tokens': 100, 'padding_tokens': 1648}) for p in rows)
        with self.assertRaises(ValueError):
            build_fresh_node(singleton, node=0, iteration=1)
        with self.assertRaisesRegex(RuntimeError, 'source capture rejected'):
            capture_fresh_action58_update(object(), precompute_mrope=True)


if __name__ == '__main__':
    unittest.main()
