"""CPU-only contracts for binding an explicitly admitted ptxas executable."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


CONTRACT = Path(__file__).resolve().parents[1] / 'contract'
sys.path.insert(0, str(CONTRACT))
spec = importlib.util.spec_from_file_location('owner_mfsdp_tiny_node_guard',
                                              CONTRACT / 'owner_mfsdp_tiny_node_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class PtxasContract(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='owner-ptxas-unit-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ptxas = self.root / 'ptxas'
        self.script('printf "Cuda compilation tools, release 13.2, V13.2.78\\n"\n')

    def script(self, body):
        self.ptxas.write_text('#!/bin/sh\n' + body)
        self.ptxas.chmod(0o700)

    def identity(self):
        return {'ptxas_path': str(self.ptxas),
                'ptxas_sha256': hashlib.sha256(self.ptxas.read_bytes()).hexdigest(),
                'ptxas_version': 'V13.2.78'}

    def test_valid_executable_hash_and_version(self):
        identity = self.identity()
        self.assertEqual(guard.validate_ptxas(identity), identity)

    def test_absent_and_nonexecutable_rejected(self):
        identity = self.identity()
        self.ptxas.chmod(0o600)
        with self.assertRaises((ValueError, OSError, subprocess.SubprocessError)):
            guard.validate_ptxas(identity)
        self.ptxas.unlink()
        with self.assertRaises((ValueError, OSError, subprocess.SubprocessError)):
            guard.validate_ptxas(identity)

    def test_changed_binary_rejected(self):
        identity = self.identity()
        self.script('printf "Cuda compilation tools, release 13.2, V13.2.78\\n"\n# changed\n')
        with self.assertRaises((ValueError, OSError, subprocess.SubprocessError)):
            guard.validate_ptxas(identity)

    def test_version_mismatch_and_execution_failure_rejected(self):
        self.script('printf "Cuda compilation tools, release 13.2, V13.2.77\\n"\n')
        identity = self.identity()
        with self.assertRaises((ValueError, OSError, subprocess.SubprocessError)):
            guard.validate_ptxas(identity)
        self.script('exit 23\n')
        identity = self.identity()
        with self.assertRaises((ValueError, OSError, subprocess.SubprocessError)):
            guard.validate_ptxas(identity)

    def test_worker_environment_uses_only_bound_ptxas_path(self):
        identity = {**self.identity(), 'arm': 'A1', 'config_sha256': '3' * 64,
                    'cuda_include_path': '/tmp/mock-cuda-include', 'cc_path': '/tmp/mock-cc'}
        source = {'PATH': '/usr/bin', 'TRITON_PTXAS_PATH': '/untrusted/ptxas',
                  'TRITON_LIBDEVICE_PATH': '/untrusted/device', 'TRITON_DUMP_DIR': '/untrusted/dump',
                  'PTXAS_OPTIONS': '--untrusted', 'DISABLE_PTXAS_OPT': '1',
                  'NVPTX_ENABLE_DUMP': '1', 'LLVM_IR_ENABLE_DUMP': '1',
                  'CUDA_VISIBLE_DEVICES': '7'}
        env = guard.make_worker_env(source, identity=identity, node=0, devices=[0, 1], root=self.root,
                                    config=self.root/'config.json', megatron_root=self.root)
        self.assertEqual(env['TRITON_PTXAS_PATH'], str(self.ptxas))
        self.assertEqual({key for key in env if key.startswith('TRITON_')},
                         {'TRITON_PTXAS_PATH', 'TRITON_CUDACRT_PATH', 'TRITON_CUDART_PATH'})
        for key in ('PTXAS_OPTIONS', 'DISABLE_PTXAS_OPT', 'NVPTX_ENABLE_DUMP', 'LLVM_IR_ENABLE_DUMP'):
            self.assertNotIn(key, env)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0,1')


if __name__ == '__main__':
    unittest.main()
