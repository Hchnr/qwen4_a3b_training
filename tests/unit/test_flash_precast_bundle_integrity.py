import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT=Path(__file__).resolve().parents[2]
path=ROOT/'tests/experimental/launcher_signal_contract/precast_bundle_integrity.py'
spec=importlib.util.spec_from_file_location('precast_bundle_integrity_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class IntegrityTest(unittest.TestCase):
    def test_rejects_file_and_manifest_tampering_and_symlinks(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            root=Path(d).resolve();content=b'hello\n';(root/'file').write_bytes(content)
            line=hashlib.sha256(content).hexdigest()+'  file\n'
            (root/'bundle.sha256').write_text(line)
            expected=hashlib.sha256(line.encode()).hexdigest()
            module.verify(root,expected)
            (root/'file').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):module.verify(root,expected)
            (root/'file').unlink();(root/'file').symlink_to('/etc/passwd')
            with self.assertRaisesRegex(ValueError,'invalid bundle source'):module.verify(root,expected)
            (root/'bundle.sha256').write_text(line+'\n')
            with self.assertRaisesRegex(ValueError,'manifest changed'):module.verify(root,expected)


if __name__=='__main__':unittest.main()
