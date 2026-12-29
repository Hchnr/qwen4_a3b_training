"""CPU mocks for exit evidence; no GPU, native training, or real WORLD16."""
import copy
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from qwen_sft.megatron.flash_next.exit_phase import publish_exit_phase, validate_exit_reports
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic


RUN_ID = '0123456789abcdef0123456789abcdef'


def reports():
    return [{'error': None, 'rank': i, 'local_rank': i % 8, 'local_world_size': 8,
             'run_id': RUN_ID, 'iteration': 60, 'committed': True, 'skipped': False,
             'host': 'node-a' if i < 8 else 'node-b', 'pid': 1000 + i, 'starttime': 2000 + i}
            for i in range(16)]


class FakeWorld:
    def __init__(self, failure=None):
        self.failure = failure
        self.called = 0

    def is_initialized(self): return True
    def get_world_size(self): return 16
    def get_rank(self): return 0

    def all_gather_object(self, target, local):
        self.called += 1
        if self.failure:
            raise RuntimeError('injected collective failure')
        rows = reports()
        for row in rows[:8]: row['host'] = socket.gethostname()
        if rows[8]['host'] == rows[0]['host']:
            for row in rows[8:]: row['host'] = 'different-test-host'
        rows[0] = local
        target[:] = rows


class ExitPhaseTest(unittest.TestCase):
    @patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '8', 'RANK': '0',
                             'QWEN_DIAGNOSTIC_EXIT_RUN_ID': RUN_ID})
    def test_opt_in_requires_local_and_run_identity(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            root = Path(temp)
            (root / 'init').mkdir()
            (root / 'proof').write_text('{}')
            args = SimpleNamespace(no_checkpoint=True, init=root / 'init', resume=None,
                validate_config=False, stop_after_save=None, stop_after_step=60, import_proof=root / 'proof',
                out=root / 'output', diagnostic_local_output=True, memory_diagnostic_timing=False,
                diagnostic_exit_grace=False)
            settings = SimpleNamespace(model=SimpleNamespace(is_flash_next=True, freeze_ngram_embeddings=True),
                parallel=SimpleNamespace(megatron_fsdp=True), train=SimpleNamespace(optimizer_cpu_offload=True,
                cpu_optimizer_bucket_bytes=1024, flash_streaming_dcp=False))
            self.assertIsNone(MemoryDiagnostic.from_args(args, settings).exit_phase_run_id)
            args.diagnostic_exit_grace = True
            self.assertEqual(MemoryDiagnostic.from_args(args, settings).exit_phase_run_id, RUN_ID)
            args.diagnostic_local_output = False
            with self.assertRaises(ValueError): MemoryDiagnostic.from_args(args, settings)
            args.diagnostic_local_output = True
            with patch.dict(os.environ, {'QWEN_DIAGNOSTIC_EXIT_RUN_ID': 'invalid'}):
                with self.assertRaises(ValueError): MemoryDiagnostic.from_args(args, settings)

    def test_complete_world_and_negative_records(self):
        good = reports()
        self.assertEqual(validate_exit_reports(good, run_id=RUN_ID, stop_step=60)['world_size'], 16)
        for mutator in (lambda r: r.pop(), lambda r: r.__setitem__(15, copy.deepcopy(r[0])),
                        lambda r: r[3].update(iteration=59), lambda r: r[3].update(skipped=True),
                        lambda r: r[3].update(committed=False), lambda r: r[3].update(error='failed'),
                        lambda r: r[3].update(run_id='f' * 32), lambda r: r[8].update(host='node-a'),
                        lambda r: r[3].update(pid=1), lambda r: r[3].update(local_rank=2)):
            bad = copy.deepcopy(good)
            mutator(bad)
            with self.assertRaises(ValueError):
                validate_exit_reports(bad, run_id=RUN_ID, stop_step=60)

    @patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '8'})
    def test_atomic_marker_and_no_overwrite(self):
        loader = SimpleNamespace(iteration=60, pending=(), dp_size=16, dp_rank=0)
        with tempfile.TemporaryDirectory() as temp:
            world = FakeWorld()
            publish_exit_phase(loader, output=temp, run_id=RUN_ID, stop_step=60, distributed=world)
            marker = Path(temp, 'exit_phase_world16.json')
            self.assertEqual(json.loads(marker.read_text())['phase'], 'ALL_RANKS_END_CALLBACK')
            self.assertEqual(sorted(p.name for p in Path(temp).iterdir()), [marker.name])
            with self.assertRaises(FileExistsError):
                publish_exit_phase(loader, output=temp, run_id=RUN_ID, stop_step=60, distributed=world)
            self.assertEqual(world.called, 2)

    @patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '8'})
    def test_local_uncommitted_and_collective_failure_never_write(self):
        for loader, world in ((SimpleNamespace(iteration=59, pending=(), dp_size=16, dp_rank=0), FakeWorld()),
                              (SimpleNamespace(iteration=60, pending=(1,), dp_size=16, dp_rank=0), FakeWorld()),
                              (SimpleNamespace(iteration=60, pending=(), dp_size=16, dp_rank=0), FakeWorld(True))):
            with tempfile.TemporaryDirectory() as temp, self.assertRaises((ValueError, RuntimeError)):
                try:
                    publish_exit_phase(loader, output=temp, run_id=RUN_ID, stop_step=60, distributed=world)
                finally:
                    self.assertFalse(list(Path(temp).iterdir()))


if __name__ == '__main__': unittest.main(verbosity=2)
