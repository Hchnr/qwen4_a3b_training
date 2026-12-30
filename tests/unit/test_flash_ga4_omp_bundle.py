import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('ga4_bundle', ROOT / 'tools/flash_ga4_omp/prepare_bundle.py')
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)

def sha(b):
    return hashlib.sha256(b).hexdigest()

class BundleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name)
        self.base = self.p / 'base'; self.base.mkdir()
        self.repo = self.p / 'repo'; self.repo.mkdir()
        (self.base/'original').write_bytes(b'baseline')
        (self.repo/'changed').write_bytes(b'candidate')
        self.manifest = (sha(b'baseline') + '  original\n').encode()
        (self.base/'source.sha256').write_bytes(self.manifest)
        self.patches = [patch.object(bundle, 'BASE_MANIFEST_SHA', sha(self.manifest)),
                        patch.object(bundle, 'REPLACEMENTS', {'original': ('changed', sha(b'candidate'))}),
                        patch('sys.argv', ['prepare_bundle', '--baseline', str(self.base), '--repo', str(self.repo), '--output', str(self.p/'out')])]
        for x in self.patches:
            x.start(); self.addCleanup(x.stop)
    def test_copy_and_pinning(self):
        bundle.main()
        self.assertEqual((self.p/'out/original').read_bytes(), b'candidate')
        self.assertEqual((self.p/'out/source.sha256').read_text(), sha(b'candidate')+'  original\n')
    def test_reject_mutated_baseline(self):
        (self.base/'original').write_bytes(b'tampered')
        with self.assertRaises(ValueError): bundle.main()
        self.assertFalse((self.p/'out').exists())
    def test_reject_mutated_candidate(self):
        (self.repo/'changed').write_bytes(b'tampered')
        with self.assertRaises(ValueError): bundle.main()
        self.assertFalse((self.p/'out').exists())
    def test_reject_symlink(self):
        (self.repo/'changed').unlink(); (self.repo/'changed').symlink_to(self.base/'original')
        with self.assertRaises(ValueError): bundle.main()
    def test_reject_unsafe_manifest_path(self):
        bad = (sha(b'baseline') + '  ../escape\n').encode()
        (self.base/'source.sha256').write_bytes(bad)
        with patch.object(bundle, 'BASE_MANIFEST_SHA', sha(bad)), self.assertRaises(ValueError): bundle.main()

    def test_new_final_gate_file_is_pinned(self):
        (self.repo/'new').write_bytes(b'final-gate')
        replacements = {'original': ('changed', sha(b'candidate')),
                        'monitor/final_gate.py': ('new', sha(b'final-gate'))}
        with patch.object(bundle, 'REPLACEMENTS', replacements), \
             patch.object(bundle, 'NEW_SOURCES', {'monitor/final_gate.py'}):
            bundle.main()
        self.assertEqual((self.p/'out/monitor/final_gate.py').read_bytes(), b'final-gate')

    def test_final_gate_name_cannot_collide_with_baseline(self):
        (self.base/'new').write_bytes(b'existing')
        manifest = self.manifest + (sha(b'existing') + '  new\n').encode()
        (self.base/'source.sha256').write_bytes(manifest)
        (self.repo/'new').write_bytes(b'final-gate')
        replacements = {'original': ('changed', sha(b'candidate')),
                        'new': ('new', sha(b'final-gate'))}
        with patch.object(bundle, 'BASE_MANIFEST_SHA', sha(manifest)), \
             patch.object(bundle, 'REPLACEMENTS', replacements), \
             patch.object(bundle, 'NEW_SOURCES', {'new'}), self.assertRaises(ValueError):
            bundle.main()
        self.assertFalse((self.p/'out').exists())

if __name__ == '__main__': unittest.main()
