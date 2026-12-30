import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


CONTRACT = Path(__file__).parents[1] / 'contract'
sys.path.insert(0, str(CONTRACT))
spec = importlib.util.spec_from_file_location('owner_placement_nccl_runner', CONTRACT / 'owner_placement_nccl_runner.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerAdmissionTest(unittest.TestCase):
    def test_explicit_unique_local_device_indices(self):
        self.assertEqual(runner.parse_devices('0,1,2,3'), [0, 1, 2, 3])
        for bad in ('', '0,1,2', '0,1,2,2', '0,1,2,8', '0,1,2,-1', 'GPU-0,1,2,3'):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                runner.parse_devices(bad)

    def test_lock_conflict_fails_closed_and_releases_partial_acquisition(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            blocker = os.open(root / 'qwen-expert-retain-gpu1.lock', os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(blocker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with self.assertRaises(BlockingIOError):
                    runner.lock_devices([0, 1], root)
                # Earlier acquired locks must not leak on admission failure.
                fd = os.open(root / 'qwen-expert-retain-gpu0.lock', os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
            finally:
                os.close(blocker)

    def test_conflicting_pair_lock_blocks_member_and_releases_acquired_locks(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            blocker = os.open(root / 'qwen-qsa-gpu45.lock', os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(blocker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with self.assertRaises(BlockingIOError):
                    runner.lock_devices([4], root)
                fd = os.open(root / 'qwen-expert-retain-gpu4.lock', os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
            finally:
                os.close(blocker)

    def test_nvml_query_requires_idle_targets_and_no_compute_app(self):
        gpu = '0, GPU-a, 0\n1, GPU-b, 3\n2, GPU-c, 0\n3, GPU-d, 0\n'
        with patch.object(runner.subprocess, 'check_output', side_effect=[gpu, '']):
            runner.ensure_gpu_idle([0, 1, 2, 3])
        with patch.object(runner.subprocess, 'check_output', side_effect=[gpu, 'GPU-b, 3\n']):
            with self.assertRaisesRegex(RuntimeError, 'active compute'):
                runner.ensure_gpu_idle([0, 1, 2, 3])
        with patch.object(runner.subprocess, 'check_output', side_effect=[gpu.replace('GPU-b, 3', 'GPU-b, 17')]):
            with self.assertRaisesRegex(RuntimeError, 'not idle'):
                runner.ensure_gpu_idle([0, 1, 2, 3])
        with patch.object(runner.subprocess, 'check_output', side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                runner.ensure_gpu_idle([0, 1, 2, 3])

    def test_nccl_worker_rejects_missing_opt_in_before_cuda(self):
        root = CONTRACT.parents[1]
        env = {key: value for key, value in os.environ.items() if not key.startswith('OWNER_TEST_')}
        env.update(OWNER_TEST_BACKEND='nccl', CUDA_VISIBLE_DEVICES='',
                   PYTHONPATH=str(root / 'src') + ':' + str(root))
        result = subprocess.run([sys.executable, str(CONTRACT / 'owner_placement_nccl_worker.py')],
                                env=env, capture_output=True, text=True, timeout=20, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('explicit NCCL opt-in required', result.stderr)

    def test_controlled_distributed_environment(self):
        source = {'PATH': '/bin', 'NCCL_SOCKET_IFNAME': 'untrusted',
                  'TORCH_NCCL_BLOCKING_WAIT': '1', 'CUDA_LAUNCH_BLOCKING': '1',
                  'OWNER_TEST_ENABLE_NCCL': '0', 'RANK': '9'}
        env = runner.worker_environment(Path('/tmp/fake'), 'nccl', [0, 1, 2, 3], source)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0,1,2,3')
        self.assertEqual(env['OWNER_TEST_ENABLE_NCCL'], '1')
        self.assertEqual(env['TORCH_NCCL_BLOCKING_WAIT'], '0')
        self.assertEqual(env['TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC'], '2000')
        self.assertNotIn('NCCL_SOCKET_IFNAME', env)
        self.assertNotIn('CUDA_LAUNCH_BLOCKING', env)
        self.assertNotIn('RANK', env)

    def test_fault_phase_gate_requires_four_ranks_and_rank2_cleanup(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            for rank in range(4):
                phases = ['worker_started', 'after_fault_barrier']
                if rank == 2:
                    phases += ['before_injected_raise', 'exception', 'before_destroy', 'after_destroy']
                (folder / f'rank{rank}.phase.jsonl').write_text(''.join(
                    json.dumps({'rank': rank, 'phase': phase, 'monotonic_ns': i}) + '\n'
                    for i, phase in enumerate(phases)))
            self.assertTrue(runner.fault_phases_pass(folder))
            rank2 = folder / 'rank2.phase.jsonl'
            rank2.write_text(rank2.read_text().replace('after_destroy', 'missing_destroy'))
            self.assertFalse(runner.fault_phases_pass(folder))
            (folder / 'rank0.phase.jsonl').unlink()
            self.assertFalse(runner.fault_phases_pass(folder))

    def test_fail_fast_phase_gate_requires_skip_and_forbids_destroy(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            for rank in range(4):
                phases = ['worker_started', 'after_fault_barrier']
                if rank == 2:
                    phases += ['before_injected_raise', 'exception', 'skip_destroy_on_error']
                (folder / f'rank{rank}.phase.jsonl').write_text(''.join(
                    json.dumps({'rank': rank, 'phase': phase, 'monotonic_ns': i}) + '\n'
                    for i, phase in enumerate(phases)))
            self.assertTrue(runner.fault_phases_pass(folder, fail_fast=True))
            self.assertFalse(runner.fault_phases_pass(folder))
            rank2 = folder / 'rank2.phase.jsonl'
            with rank2.open('a') as output:
                output.write(json.dumps({'rank': 2, 'phase': 'before_destroy', 'monotonic_ns': 10}) + '\n')
            self.assertFalse(runner.fault_phases_pass(folder, fail_fast=True))

    def test_fail_fast_requires_fault_observation(self):
        result = subprocess.run([sys.executable, str(CONTRACT / 'owner_placement_nccl_runner.py'),
                                 '--backend', 'gloo', '--fault-fail-fast'],
                                capture_output=True, text=True, timeout=20, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('fault-fail-fast requires fault-observe', result.stderr)


if __name__ == '__main__':
    unittest.main()
