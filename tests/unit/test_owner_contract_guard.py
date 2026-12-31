import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.experimental.owner_contract_guard import node_guard as guard
from tools.experimental.owner_contract_guard import make_identity
from tools.experimental.flash_next_owner_contract_math import synthetic_mapping_sha256


def identity():
    return {'version': 'owner-mfsdp-ep8-v1', 'session': '1' * 64, 'arm': 'AABB',
        'source_sha256': '2' * 64, 'config_sha256': '3' * 64, 'python_sha256': '4' * 64,
        'megatron_sha256': '5' * 64, 'runtime_sha256': '6' * 64, 'mapping_sha256': synthetic_mapping_sha256(),
        'ptxas_path': '/tmp/ptxas', 'ptxas_sha256': '8' * 64, 'ptxas_version': 'V13.2.78',
        'cuda_include_path': '/tmp/include', 'cuda_headers_sha256': '9' * 64,
        'cc_path': '/tmp/cc', 'cc_sha256': 'a' * 64, 'master_addr': '127.0.0.1',
        'master_port': 29530, 'control_port': 29531, 'world_size': 16,
        'local_world_size': 8, 'no_checkpoint': True, 'synthetic_only': True, 'timeout_seconds': 60}


class OwnerGuardTest(unittest.TestCase):
    def test_identity_and_mapping_are_bound(self):
        value = identity()
        self.assertEqual(guard.check_identity(value), value)
        self.assertEqual(guard.mapping_hash('AABB'), synthetic_mapping_sha256())
        for key, wrong in (('world_size', 4), ('local_world_size', 2), ('arm', 'B'), ('no_checkpoint', False)):
            with self.assertRaises(ValueError):
                guard.check_identity({**value, key: wrong})

    def test_eight_gpu_locks_block_then_release(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            fds = guard.acquire_locks(list(range(8)), path)
            try:
                self.assertEqual(len(fds), 56)
                fd = os.open(path / 'qwen-qsa-gpu67.lock', os.O_RDWR)
                try:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
            finally:
                for fd in fds:
                    os.close(fd)
            again = guard.acquire_locks(list(range(8)), path)
            for fd in again:
                os.close(fd)

    def test_lock_conflict_releases_earlier_acquisitions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            blocker = os.open(path / 'qwen-qsa-gpu67.lock', os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(blocker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with self.assertRaises(BlockingIOError):
                    guard.acquire_locks(list(range(8)), path)
                fd = os.open(path / 'qwen-expert-retain-gpu0.lock', os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
            finally:
                os.close(blocker)

    def test_symlink_lock_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            target = path / 'target'
            target.write_text('preserved')
            (path / 'qwen-qsa-gpu67.lock').symlink_to(target)
            with self.assertRaises(OSError):
                guard.acquire_locks(list(range(8)), path)
            self.assertEqual(target.read_text(), 'preserved')

    def test_identity_preparation_is_private_and_does_not_launch_gpu(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            config = root / 'config.json'; config.write_text('{}')
            executable = root / 'binary'; executable.write_bytes(b'fake')
            include = root / 'include'; include.mkdir()
            args = SimpleNamespace(root=str(root), config=str(config), python=str(executable),
                megatron_root=str(root), ptxas=str(executable), cc=str(executable), cuda_include=str(include),
                output=root/'identity.json', session='1'*64, master_addr='127.0.0.1',
                master_port=29530, control_port=29531, timeout_seconds=60, node=0)
            with patch('tools.experimental.owner_contract_guard.make_identity.subprocess.check_output',
                       return_value='ptxas V13.2.78'), \
                 patch.object(guard, 'tree_hash', return_value='2'*64), \
                 patch.object(guard, 'compute_cuda_headers_digest', return_value='3'*64), \
                 patch.object(guard, 'validate_runtime_origins', return_value={'runtime_sha256':'4'*64}), \
                 patch.object(guard, 'source_preflight'), patch.object(guard, 'validate_driver_compile'):
                result = make_identity.prepare(args)
            self.assertEqual(result['runtime_sha256'], '4'*64)
            self.assertEqual(json.loads(args.output.read_text()), result)
            self.assertEqual(args.output.stat().st_mode & 0o777, 0o600)

    def test_timeout_reaps_the_owned_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / 'child.log')
            program = ("from pathlib import Path; import os,sys; "
                       "from tools.experimental.owner_contract_guard.subreaper import _run_subreaped; "
                       "rc,info=_run_subreaped([sys.executable,'-c','import time; time.sleep(10)'],"
                       "os.environ,Path(sys.argv[1]),0.3,grace_seconds=0.2,drain_seconds=3); "
                       "assert rc==124 and info['tree_empty_echild'] and info['timed_out']")
            subprocess.run([sys.executable, '-c', program, output], check=True, timeout=10)

    def test_two_node_handshake_accepts_matching_and_rejects_mismatch(self):
        def exchange(mismatch):
            sockets = socket.socketpair()
            for sock in sockets:
                sock.settimeout(3)
            values = [identity(), identity()]
            if mismatch:
                values[1]['source_sha256'] = 'b' * 64
            keys = ('source_sha256', 'config_sha256', 'python_sha256', 'megatron_sha256',
                    'runtime_sha256', 'mapping_sha256', 'ptxas_sha256', 'cuda_headers_sha256', 'cc_sha256')
            results = [None, None]
            def run(node):
                report = {'status': 'PASS', 'node': node, 'no_checkpoint': True, 'synthetic_only': True,
                          'final_host': {}, 'hashes': {key: values[node][key] for key in keys}}
                try:
                    guard.authenticated_exchange(sockets[node], b'k' * 32, node, values[node], report)
                    results[node] = True
                except Exception:
                    results[node] = False
                finally:
                    sockets[node].close()
            threads = [threading.Thread(target=run, args=(node,)) for node in (0, 1)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(5)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            return results
        self.assertEqual(exchange(False), [True, True])
        self.assertEqual(exchange(True), [False, False])

    def test_local_report_requires_all_eight_rank_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for rank in range(8, 16):
                report = {'rank': rank, 'status': 'PASS', 'world_size': 16, 'ep': 8, 'edp': 2,
                          'routed_experts': 512, 'topk': 10,
                          'arms': ['A1', 'A2', 'B_interleaved', 'B_zero_split'],
                          'mapping_sha256': synthetic_mapping_sha256()}
                (path / f'rank-{rank:05d}.json').write_text(json.dumps(report))
            self.assertEqual(len(guard.validate_local_reports(1, identity(), path)), 8)
            (path / 'rank-00015.json').unlink()
            with self.assertRaisesRegex(ValueError, 'missing'):
                guard.validate_local_reports(1, identity(), path)


if __name__ == '__main__':
    unittest.main()
