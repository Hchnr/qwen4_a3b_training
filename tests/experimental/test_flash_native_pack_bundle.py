"""Integrity checks use an isolated /tmp snapshot and never touch GPUs."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'/'flash_native_pack_guard'))
import prepare_bundle
import verify_sources


class SnapshotIntegrity(unittest.TestCase):
    def test_snapshot_rejects_tampering_unlisted_files_and_symlinks(self):
        with tempfile.TemporaryDirectory(prefix='pack-snapshot-',dir='/tmp') as directory:
            root=Path(directory)/'snapshot'
            record=prepare_bundle.prepare(ROOT,root)
            sha=record['manifest_sha256']
            self.assertEqual(verify_sources.verify_bundle(root,sha)['entries'],record['entries'])
            extra=root/'unexpected';extra.write_text('unexpected')
            with self.assertRaises(ValueError):verify_sources.verify_bundle(root,sha)
            extra.unlink();extra.symlink_to(root/'probe.py')
            with self.assertRaises(ValueError):verify_sources.verify_bundle(root,sha)
            extra.unlink()
            (root/'probe.py').write_text('altered')
            with self.assertRaises(ValueError):verify_sources.verify_bundle(root,sha)


if __name__=='__main__':unittest.main()
