"""CPU-only research integration with the actual runtime audit and collator."""
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths
from tools.flash_next_stage4_mfu_geometry import capture_pending_geometry, commit_audited_update
from tools.flash_next_stage4_no_save_replay import NoSaveReplayLoader, NoSaveReplaySession
from tools.flash_next_stage4_real_data_audit import check_pack


class Reader:
    def read_step(self, step):
        return {'step': step, 'target_rank': 0, 'variant': 'B', 'training_authorized': False,
                'packs': [[{'private_id': f'private-{step}-{i}'}] for i in range(3)]}

    def close(self):
        pass


def fetch(_occurrence):
    tokens = torch.arange(6).reshape(1, 6)
    return TokenBatch(tokens, tokens + 1, torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float32),
                      torch.ones((1, 3)), torch.tensor([[1, 2, 2]]), SequenceLengths(2, 4, 1, 6))


def make():
    loader = NoSaveReplayLoader(Reader(), rank=0, dp_size=1, variant='B', fetch=fetch,
                                collate=lambda batches, physical: check_pack(
                                    batches, physical, precompute_mrope=False))
    return NoSaveReplaySession(loader)


class GeometryAuditContract(unittest.TestCase):
    def test_actual_audit_accepts_derived_geometry_but_not_private_record(self):
        session = make()
        ticks = iter((1.0, 3.0))
        output = SimpleNamespace(ce=torch.zeros(1), mtp=torch.zeros(1), qsa_queries=(0,) * 13)
        with TemporaryDirectory() as temp:
            audit = FlashRuntimeAudit(Path(temp), 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                                      synchronize=lambda: None, clock=lambda: next(ticks))
            audit.begin(1)
            session.begin_update()
            for _ in range(3):
                audit.observe(next(session), output)
            audit.end()
            private_records = session.loader.pending
            with self.assertRaisesRegex(RuntimeError, 'trace serialization'):
                audit.commit(private_records, None)
            records = capture_pending_geometry(session)
            for slot, record in enumerate(records):
                self.assertEqual(record.to_record(), {'global_id': slot, 'sequence_length': 6,
                                                      'physical_sequence_length': 2048,
                                                      'padding_tokens': 2042, 'supervised_tokens': 4})
                with self.assertRaises(FrozenInstanceError):
                    record.global_id = 99
            payload = commit_audited_update(session, audit, optimizer_succeeded=True, router_record=None)
            self.assertEqual(session.loader.iteration, 1)
            self.assertEqual(payload['status'], 'INCOMPLETE')
            self.assertEqual([row['global_id'] for row in payload['microbatches']], [0, 1, 2])
            self.assertEqual(sum(row['nonpadding_tokens'] for row in payload['microbatches']), 18)
            self.assertNotIn('private-', str(payload))
        session.close()

    def test_rejects_partial_step_and_mutated_pending_geometry(self):
        session = make()
        with self.assertRaisesRegex(ValueError, 'fully staged'):
            capture_pending_geometry(session)
        session.begin_update()
        next(session)
        with self.assertRaisesRegex(ValueError, 'fully staged'):
            capture_pending_geometry(session)
        next(session)
        next(session)
        session.loader.pending[1].trace['supervised_tokens'] = 5
        with self.assertRaisesRegex(ValueError, 'differs'):
            capture_pending_geometry(session)
        session.abort()
        with self.assertRaisesRegex(ValueError, 'open no-save'):
            capture_pending_geometry(session)

    def test_failed_optimizer_aborts_before_commit(self):
        session = make()
        with TemporaryDirectory() as temp:
            audit = FlashRuntimeAudit(temp, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                                      synchronize=lambda: None, clock=lambda: 1.0)
            audit.begin(1)
            session.begin_update()
            for _ in range(3):
                next(session)
            with self.assertRaisesRegex(RuntimeError, 'no retry or recovery'):
                commit_audited_update(session, audit, optimizer_succeeded=False, router_record=None)
            self.assertTrue(session._closed)
            self.assertEqual(session.loader.iteration, 0)
            self.assertEqual(list(Path(temp).rglob('*.json')), [])

    def test_audit_failure_poisoned_after_local_commit_without_rollback(self):
        session = make()
        with TemporaryDirectory() as temp:
            audit = FlashRuntimeAudit(temp, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                                      synchronize=lambda: None, clock=lambda: 1.0)
            audit.begin(1)
            session.begin_update()
            for _ in range(3):
                next(session)
            with patch.object(audit, 'commit', side_effect=OSError('synthetic private detail')):
                with self.assertRaisesRegex(RuntimeError, 'no retry or recovery') as failure:
                    commit_audited_update(session, audit, optimizer_succeeded=True, router_record=None)
            self.assertNotIn('synthetic private detail', str(failure.exception))
            self.assertTrue(session._closed)
            self.assertEqual(session.loader.iteration, 1)


if __name__ == '__main__':
    unittest.main()
