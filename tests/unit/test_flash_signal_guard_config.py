"""CPU checks for explicit trace opt-in and source-bound tracer identity."""
import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / 'tools/experimental/diagnostic_supervision/make_guard_config.py'
spec = importlib.util.spec_from_file_location('signal_guard_config', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SignalGuardConfigTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='flash-config-test-', dir='/tmp')
        self.root = Path(self.temp.name).resolve()
        self.run = self.root / 'run'; self.run.mkdir(mode=0o700)
        self.cfg = self.run / 'recipe.toml'; self.cfg.write_text('')
        self.checkpoint = self.root / 'checkpoint'; self.checkpoint.mkdir()
        self.proof = self.root / 'proof.json'; self.proof.write_text('{}')
        self.binary = self.run / 'signal_trace_proxy'; self.binary.write_bytes(b'test binary')
        self.binary.chmod(0o700)
        self.digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()

    def tearDown(self):
        self.temp.cleanup()

    def build(self, env):
        with patch.dict(os.environ, {'QWEN_FLASH_QSA_DENSE_IMPLICIT': '1',
                                    'QWEN_FLASH_QSA_PRECAST_TEACHER': '0', **env}, clear=True):
            return module.build(str(self.root / 'guard.json'), '0', '127.0.0.1', '39321', str(self.run),
                                str(self.cfg), str(self.root / 'training'), '60',
                                str(self.checkpoint), str(self.proof))

    def test_default_is_untraced(self):
        out = self.build({})
        self.assertEqual(out['qsa_precast_mode'], '0')
        self.assertNotIn('signal_tracer_sha256', out)
        self.assertNotIn('signal_tracer_sha256', (self.root / 'guard.json').read_text())

    def test_explicit_mode_pins_exact_binary(self):
        out = self.build({'QWEN_FLASH_TRACE_TORCHRUN_SIGNALS': '1',
                          'QWEN_FLASH_SIGNAL_TRACER_SHA256': self.digest})
        self.assertEqual(out['signal_tracer_sha256'], self.digest)

    def test_snapshot_marker_requires_trace_and_exact_hash(self):
        marker = self.run / 'signal-trace-required.json'
        marker.write_text('{"schema":1,"trace_required":true}\n')
        with self.assertRaises(ValueError):
            self.build({})
        self.assertFalse((self.root / 'guard.json').exists())
        out = self.build({'QWEN_FLASH_TRACE_TORCHRUN_SIGNALS': '1',
                          'QWEN_FLASH_SIGNAL_TRACER_SHA256': self.digest})
        self.assertEqual(out['signal_tracer_sha256'], self.digest)

    def test_invalid_required_marker_is_rejected(self):
        (self.run / 'signal-trace-required.json').write_text('{"schema":1,"trace_required":false}\n')
        with self.assertRaises(ValueError):
            self.build({'QWEN_FLASH_TRACE_TORCHRUN_SIGNALS': '1',
                        'QWEN_FLASH_SIGNAL_TRACER_SHA256': self.digest})
        self.assertFalse((self.root / 'guard.json').exists())

    def test_missing_wrong_or_unrequested_hash_is_rejected(self):
        for env in ({'QWEN_FLASH_TRACE_TORCHRUN_SIGNALS': '1'},
                    {'QWEN_FLASH_TRACE_TORCHRUN_SIGNALS': '1', 'QWEN_FLASH_SIGNAL_TRACER_SHA256': '0' * 64},
                    {'QWEN_FLASH_SIGNAL_TRACER_SHA256': self.digest},
                    {'QWEN_FLASH_TRACE_TORCHRUN_SIGNALS': 'bad'}):
            with self.subTest(env=env), self.assertRaises((ValueError, OSError)):
                self.build(env)
            self.assertFalse((self.root / 'guard.json').exists())

    def test_symlink_or_group_writable_binary_is_rejected(self):
        self.binary.chmod(0o720)
        env = {'QWEN_FLASH_TRACE_TORCHRUN_SIGNALS': '1', 'QWEN_FLASH_SIGNAL_TRACER_SHA256': self.digest}
        with self.assertRaises(ValueError):
            self.build(env)
        real = self.root / 'real'; self.binary.rename(real); self.binary.symlink_to(real)
        with self.assertRaises(ValueError):
            self.build(env)
        self.assertFalse((self.root / 'guard.json').exists())


if __name__ == '__main__':
    unittest.main()
