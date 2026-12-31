import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.flash_next_stage4_three_k_guard_config import CONFIG, CONFIG_GA4, MODULE, build


class ThreeKGuardConfigTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='three-k-guard-test-', dir='/tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / 'run'
        files = {CONFIG: b'config', CONFIG_GA4: b'config4', 'src/qwen_sft/__init__.py': b'',
                 'tools/flash_next_stage4_three_k_rank.py': b'pass\n'}
        for name, data in files.items():
            path = self.run / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (self.run / 'source.sha256').write_text(''.join(
            hashlib.sha256(data).hexdigest() + '  ' + name + '\n' for name, data in files.items()))
        self.checkpoint = self.root / 'checkpoint'
        self.checkpoint.mkdir()
        self.proof = self.root / 'proof.json'
        self.proof.write_text('{}')
        self.env = {'QWEN_THREE_K_VARIANT': 'B', 'QWEN_THREE_K_COMPARISON': 'single_arm',
                    'QWEN_THREE_K_STEPS': '60', 'QWEN_THREE_K_NONCE': 'a' * 64,
                    'QWEN_FLASH_QSA_DENSE_IMPLICIT': '0', 'QWEN_FLASH_QSA_PRECAST_TEACHER': '0',
                    'QWEN_THREE_K_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8'}

    def generate(self):
        return build(self.root / 'guard.json', '0', 'master', '24000', self.run,
                     self.run / CONFIG, self.root / 'training', '60', self.checkpoint, self.proof)

    def test_existing_guard_contract_targets_research_entry(self):
        with patch.dict(os.environ, self.env, clear=True):
            result = self.generate()
        self.assertEqual(result['module'], MODULE)
        self.assertEqual(result['local_world_size'], 8)
        self.assertIn('--no-checkpoint', result['module_args'])
        self.assertIn('--diagnostic-local-output', result['module_args'])
        self.assertEqual(result, json.loads((self.root / 'guard.json').read_text()))
        self.assertEqual((self.root / 'guard.json').stat().st_mode & 0o777, 0o600)

    def test_ga4_requires_matching_config_and_snapshot(self):
        with patch.dict(os.environ, self.env | {'QWEN_THREE_K_GA':'4'}, clear=True):
            with self.assertRaises(ValueError):self.generate()
            result=build(self.root/'guard.json','0','master','24000',self.run,
                         self.run/CONFIG_GA4,self.root/'training','60',self.checkpoint,self.proof)
        self.assertIn(str(self.run/CONFIG_GA4),result['module_args'])

    def test_source_tamper_and_unlisted_python_fail_closed(self):
        for mode in ('tampered', 'unlisted'):
            with self.subTest(mode=mode), patch.dict(os.environ, self.env, clear=True):
                target = self.run / ('tools/flash_next_stage4_three_k_rank.py' if mode == 'tampered'
                                     else 'tools/unlisted.py')
                target.write_text('changed')
                with self.assertRaises(ValueError): self.generate()
                self.assertFalse((self.root / 'guard.json').exists())
                if mode == 'tampered': target.write_text('pass\n')

    def test_mismatched_modes_or_legacy_window_fail_closed(self):
        changes = ({'QWEN_THREE_K_VARIANT': 'A_prime'}, {'QWEN_THREE_K_COMPARISON': 'paired'},
                   {'QWEN_THREE_K_STEPS': '59'}, {'QWEN_THREE_K_NONCE': 'bad'},
                   {'QWEN_FLASH_QSA_PRECAST_TEACHER': '1'}, {'QWEN_THREE_K_RECEIPT_FD': '5'},
                   {'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8'}, {'OMP_NUM_THREADS': '2'},
                   {'QWEN_FLASH_MFU_WINDOW': '10:59'}, {'QWEN_FLASH_MFU_SESSION': 'test'})
        for change in changes:
            with self.subTest(change=change), patch.dict(os.environ, self.env | change, clear=True):
                with self.assertRaises(ValueError): self.generate()
                self.assertFalse((self.root / 'guard.json').exists())

    def test_node_entry_rejects_old_recipe_before_any_gpu_work(self):
        shell = Path(__file__).resolve().parents[2] / 'tools/flash_next_stage4_three_k_train_node.sh'
        subprocess.run(['bash', '-n', str(shell)], check=True)
        args = ['bash', str(shell), '/tmp', '0', 'diagnostic', '24000', '/tmp', '/tmp',
                'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml',
                '0' * 64, '60']
        result = subprocess.run(args, env=self.env, capture_output=True, timeout=3)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b'standalone 3K no-save', result.stderr)


if __name__ == '__main__': unittest.main()
