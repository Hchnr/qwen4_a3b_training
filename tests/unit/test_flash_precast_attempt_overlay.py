"""No-GPU, fail-closed contracts for the source-bound precast overlay."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SUP = ROOT / 'tools/experimental/diagnostic_supervision'
sys.path.insert(0, str(SUP))
spec = importlib.util.spec_from_file_location('precast_overlay_test', SUP / 'build_precast_attempt.py')
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


def digest(content):
    return hashlib.sha256(content).hexdigest()


class PrecastAttemptOverlayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='precast-overlay-test-', dir='/tmp')
        self.root = Path(self.tmp.name).resolve()
        self.candidate = self.root / 'candidate'
        self.candidate.mkdir()
        (self.candidate / 'new.py').write_bytes(b'new training code\n')
        (self.candidate / 'mode.py').write_bytes(b'diagnostic mode helper\n')
        self.overlays = {
            'src/qwen_sft/train.py': (digest(b'old training code\n'), 'new.py', digest(b'new training code\n')),
            'precast_mode.py': (None, 'mode.py', digest(b'diagnostic mode helper\n')),
        }

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, identifier):
        dest = self.root / f'flash-ga4-omp16-{identifier}'
        run = dest / 'run'
        (run / 'src/qwen_sft').mkdir(parents=True)
        (run / 'src/qwen_sft/train.py').write_bytes(b'old training code\n')
        (run / 'untouched.txt').write_bytes(b'unchanged data\n')
        names = ['src/qwen_sft/train.py', 'untouched.txt']
        (run / 'source.sha256').write_text(''.join(
            f'{overlay.base.sha(run/name)}  {name}\n' for name in names))
        source_sha = overlay.base.sha(run / 'source.sha256')
        scripts = {
            'launch-supervisor-node.sh': '#!/bin/bash\n',
            'locked-admit-launch.sh': f'#!/bin/bash\nbase={dest}\nrun=$base/run\nexit 0\n',
            'start-node.sh': (f'#!/bin/bash\nset -e\nunset FLA_TILELANG QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY\n'
                              f'run={run}\naudit={dest}/audit\n'
                              "assert i['source_sha256']==h and i['ga']==4 and i['qsa_mode']==1\n"),
            'proof-node.sh': '#!/bin/bash\nset -u -o pipefail\n',
            'preflight-node.sh': f'#!/bin/bash\n# pin {source_sha}\n--qsa-mode 1 --output result\n',
            'verify-identity.py': ('import hashlib,json,sys,time\n'
                                   "before=dict(old['identity']); after=dict(new['identity'])\n"
                                   f'# pin {source_sha}\n'),
        }
        for name, body in scripts.items():
            (dest / name).write_text(body)
        (dest / 'outer-files.sha256').write_text(''.join(
            f'{overlay.base.sha(dest/name)}  {name}\n' for name in overlay.base.SCRIPTS))
        return dest, source_sha

    def apply(self, dest, source_sha, mode):
        with patch.object(overlay, 'C26_SOURCE_SHA', source_sha), \
             patch.object(overlay, 'OVERLAYS', self.overlays), \
             patch.object(overlay.base, 'validate_ga_pins'):
            return overlay.apply_overlay(dest, self.candidate, mode)

    def test_both_modes_bind_outer_identity_but_share_source(self):
        first, source0 = self.fixture('c9011')
        second, source1 = self.fixture('c9012')
        a = self.apply(first, source0, 0)
        b = self.apply(second, source1, 1)
        self.assertEqual(a['source_manifest_sha256'], b['source_manifest_sha256'])
        for root, mode in ((first, 0), (second, 1)):
            self.assertTrue((root / 'precast-built.json').is_file())
            self.assertIn(f'--precast-mode {mode}', (root / 'preflight-node.sh').read_text())
            self.assertIn(f'QWEN_FLASH_QSA_PRECAST_TEACHER={mode}', (root / 'start-node.sh').read_text())
            self.assertIn(f"after.pop('qsa_precast_mode')=={mode}", (root / 'verify-identity.py').read_text())
            self.assertFalse((root / 'run/diagnostic-peer-token').exists())
            self.assertFalse(list(root.glob('launch-go-admitted-*')))
            self.assertEqual((root / 'run/untouched.txt').read_bytes(), b'unchanged data\n')
            overlay.base.validate_outer(root)

    def test_tampered_overlay_has_no_seal_and_both_start_paths_refuse(self):
        dest, source_sha = self.fixture('c9013')
        (self.candidate / 'new.py').write_bytes(b'tampered\n')
        with self.assertRaisesRegex(ValueError, 'overlay source differs'):
            self.apply(dest, source_sha, 1)
        self.assertFalse((dest / 'precast-built.json').exists())
        self.assertEqual((dest / 'run/src/qwen_sft/train.py').read_bytes(), b'old training code\n')
        for name in ('locked-admit-launch.sh', 'start-node.sh'):
            p = subprocess.run(['bash', str(dest / name), '0'], capture_output=True, timeout=5)
            self.assertEqual(p.returncode, 2, (name, p.stdout, p.stderr))
            self.assertIn(b'precast bundle incomplete', p.stderr)

    def test_invalid_mode_is_rejected_before_mutation(self):
        dest, source_sha = self.fixture('c9014')
        with self.assertRaisesRegex(ValueError, 'explicit mode'):
            self.apply(dest, source_sha, True)
        self.assertFalse((dest / 'precast-built.json').exists())
        self.assertEqual((dest / 'run/src/qwen_sft/train.py').read_bytes(), b'old training code\n')


if __name__ == '__main__':
    unittest.main()
