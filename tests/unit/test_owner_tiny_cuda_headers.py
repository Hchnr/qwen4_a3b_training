"""CPU-only CUDA header manifest and compiler environment contracts."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


CONTRACT = Path(__file__).resolve().parents[1] / 'contract'
sys.path.insert(0, str(CONTRACT))
spec = importlib.util.spec_from_file_location('owner_mfsdp_tiny_node_guard',
                                              CONTRACT / 'owner_mfsdp_tiny_node_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class CudaHeadersContract(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='owner-cuda-headers-unit-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.include = self.root / 'include'; self.include.mkdir()
        self.cuda = self.include / 'cuda.h'; self.cuda.write_text('/* driver */\n')
        self.runtime = self.include / 'cuda_runtime_api.h'; self.runtime.write_text('/* runtime */\n')
        self.dep = self.include / 'dependent.h'; self.dep.write_text('/* dependency */\n')
        self.cc = self.root / 'cc'; self.cc.write_text('#!/bin/sh\nexit 0\n'); self.cc.chmod(0o700)

    def deps(self, *paths):
        return '-: ' + ' '.join(str(path) for path in paths) + '\n'

    def standard_output(self):
        return self.deps(self.cuda, self.runtime, self.dep)

    def digest(self, output=None):
        with patch.object(guard.subprocess, 'check_output', return_value=output or self.standard_output()) as call:
            result = guard.compute_cuda_headers_digest(self.include, self.cc)
            args, kwargs = call.call_args
            self.assertIn('-MM', args[0])
            self.assertEqual(args[0][0], str(self.cc))
            self.assertIn('-I' + str(self.include), args[0])
            self.assertIn('cuda.h', kwargs['input'])
            self.assertIn('cuda_runtime_api.h', kwargs['input'])
            return result

    def identity(self):
        return {'cuda_include_path': str(self.include), 'cuda_headers_sha256': self.digest(),
                'cc_path': str(self.cc), 'cc_sha256': hashlib.sha256(self.cc.read_bytes()).hexdigest()}

    def test_header_digest_and_validation(self):
        identity = self.identity()
        with patch.object(guard.subprocess, 'check_output', return_value=self.standard_output()):
            self.assertEqual(guard.validate_cuda_headers(identity),
                             {key: identity[key] for key in ('cuda_headers_sha256', 'cc_sha256')})

    def test_header_content_and_cc_changes_rejected(self):
        identity = self.identity()
        self.dep.write_text('/* changed */\n')
        with patch.object(guard.subprocess, 'check_output', return_value=self.standard_output()):
            with self.assertRaises(ValueError):
                guard.validate_cuda_headers(identity)
        self.dep.write_text('/* dependency */\n')
        self.cc.write_text('#!/bin/sh\nexit 1\n')
        with self.assertRaises(ValueError):
            guard.validate_cuda_headers(identity)

    def test_missing_nonexecutable_and_compiler_failure_rejected(self):
        identity = self.identity()
        self.cc.chmod(0o600)
        with self.assertRaises((ValueError, OSError)):
            guard.validate_cuda_headers(identity)
        self.cc.chmod(0o700)
        with patch.object(guard.subprocess, 'check_output', side_effect=subprocess.CalledProcessError(1, 'cc')):
            with self.assertRaises((ValueError, subprocess.SubprocessError)):
                guard.validate_cuda_headers(identity)
        self.cc.unlink()
        with self.assertRaises((ValueError, OSError)):
            guard.validate_cuda_headers(identity)

    def test_incomplete_duplicate_foreign_and_symlink_dependencies_rejected(self):
        foreign = self.root / 'outside.h'; foreign.write_text('/* foreign */')
        link = self.include / 'symlink.h'; link.symlink_to(foreign)
        cases = (self.deps(self.cuda), self.deps(self.cuda, self.runtime, self.cuda),
                 self.deps(self.cuda, self.runtime, foreign), self.deps(self.cuda, self.runtime, link))
        for output in cases:
            with self.subTest(output=output):
                with patch.object(guard.subprocess, 'check_output', return_value=output):
                    with self.assertRaises(ValueError):
                        guard.compute_cuda_headers_digest(self.include, self.cc)

    def test_worker_environment_binds_compiler_and_cuda_include(self):
        identity = {**self.identity(), 'arm': 'A1', 'config_sha256': '3' * 64,
                    'ptxas_path': '/tmp/fake-ptxas'}
        source = {'PATH': '/usr/bin', 'CC': '/untrusted/cc',
                  'TRITON_CUDACRT_PATH': '/untrusted/include',
                  'TRITON_CUDART_PATH': '/untrusted/include', 'TRITON_LIBDEVICE_PATH': '/untrusted/lib'}
        env = guard.make_worker_env(source, identity=identity, node=0, devices=[0, 1], root=self.root,
                                    config=self.root/'config.json', megatron_root=self.root)
        self.assertEqual(env['CC'], str(self.cc))
        self.assertEqual(env['TRITON_CUDACRT_PATH'], str(self.include))
        self.assertEqual(env['TRITON_CUDART_PATH'], str(self.include))
        self.assertNotIn('TRITON_LIBDEVICE_PATH', env)


if __name__ == '__main__':
    unittest.main()
