import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.flash_next_stage4_three_k_bundle import BASE_REQUIRED, OVERLAYS, WATCHDOG_FILES, build
from tools.flash_next_stage4_three_k_guard_config import CONFIG, _verify_snapshot


class ThreeKBundleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='three-k-bundle-test-', dir='/tmp')
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.base, self.candidate, self.watchdog = (root / name for name in ('base', 'candidate', 'watchdog'))
        for path in (self.base, self.candidate, self.watchdog): path.mkdir()
        for name in BASE_REQUIRED:
            path = self.base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        manifest = ''.join(f'{hashlib.sha256(name.encode()).hexdigest()}  {name}\n' for name in sorted(BASE_REQUIRED))
        (self.base / 'source.sha256').write_text(manifest)
        self.pin = hashlib.sha256(manifest.encode()).hexdigest()
        self.candidate_files = {name: name.encode() for name in OVERLAYS.values()}
        self.candidate_files.update({CONFIG: b'config', 'src/qwen_sft/__init__.py': b'',
                                     'tools/flash_next_stage4_three_k_rank.py': b'pass\n'})
        self.watchdog_files = {'tools/experimental/diagnostic_supervision/' + name: name.encode()
                               for name in WATCHDOG_FILES.values()}

    def execute(self, name, **kwargs):
        def archive(repo, _revision, _prefixes):
            return iter((self.candidate_files if repo == self.candidate else self.watchdog_files).items())
        with patch('tools.flash_next_stage4_three_k_bundle._revision'), \
             patch('tools.flash_next_stage4_three_k_bundle._archive', side_effect=archive):
            return build(base=self.base, base_sha256=kwargs.get('pin', self.pin), candidate=self.candidate,
                         candidate_rev='a' * 40, watchdog=self.watchdog, destination=self.base.parent / name)

    def test_reproducible_source_bound_preparation(self):
        a, b = self.execute('run-a'), self.execute('run-b')
        self.assertEqual(a['source_manifest_sha256'], b['source_manifest_sha256'])
        self.assertFalse(a['training_authorization'])
        self.assertFalse(a['credentials_created'])
        _verify_snapshot(self.base.parent / 'run-a')
        self.assertFalse((self.base.parent / 'run-a/diagnostic-peer-token').exists())
        self.assertFalse((self.base.parent / 'run-a/diagnostic-admission-node0.ok').exists())

    def test_wrong_base_pin_and_missing_overlay_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'pin differs'):
            self.execute('wrong-pin', pin='f' * 64)
        del self.candidate_files[OVERLAYS['rank_start_barrier.py']]
        with self.assertRaisesRegex(ValueError, 'overlay missing'):
            self.execute('missing')
        self.assertFalse((self.base.parent / 'missing').exists())


if __name__ == '__main__': unittest.main()
