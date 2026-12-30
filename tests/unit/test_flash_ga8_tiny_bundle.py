"""Guard must reject altered or injected sources before it can use GPUs."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('verify_sources', ROOT/'tools/flash_ga8_tiny_guard/verify_sources.py')
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class BundleGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'srcroot/src').mkdir(parents=True)
        (self.root/'srcroot/src/model.py').write_bytes(b'model')
        (self.root/'probe.py').write_bytes(b'probe')
        self.manifest = (sha(b'probe')+'  probe.py\n'+sha(b'model')+'  srcroot/src/model.py\n').encode()
        (self.root/'source.sha256').write_bytes(self.manifest)
        self.probe = patch.object(verify, 'PROBE_SHA', sha(b'probe'))
        self.probe.start()
        self.addCleanup(self.probe.stop)

    def test_valid_bundle(self):
        report = verify.verify_bundle(self.root, sha(self.manifest))
        self.assertEqual(report['entries'], 2)

    def test_mutated_source_rejected(self):
        (self.root/'srcroot/src/model.py').write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            verify.verify_bundle(self.root, sha(self.manifest))

    def test_unmanifested_module_rejected(self):
        (self.root/'srcroot/src/unlisted.py').write_bytes(b'override')
        with self.assertRaises(ValueError):
            verify.verify_bundle(self.root, sha(self.manifest))

    def test_unmanifested_guard_helper_rejected(self):
        (self.root/'guard').mkdir()
        (self.root/'guard/admission.py').write_bytes(b'override')
        with self.assertRaises(ValueError):
            verify.verify_bundle(self.root, sha(self.manifest))

    def test_symlink_rejected(self):
        (self.root/'srcroot/src/model.py').unlink()
        (self.root/'srcroot/src/model.py').symlink_to(self.root/'probe.py')
        with self.assertRaises(ValueError):
            verify.verify_bundle(self.root, sha(self.manifest))

    def test_manifest_digest_must_be_external_pinned_value(self):
        with self.assertRaises(ValueError):
            verify.verify_bundle(self.root, '0'*64)


if __name__ == '__main__':
    unittest.main()
