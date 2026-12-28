import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('rs_profile', Path(__file__).resolve().parents[2] / 'tools/run_fsdp_rs_diag_profile.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def fixture_snapshot(tmp_path):
    root = tmp_path / 'snapshot'
    root.mkdir()
    (root / 'SOURCE_COMMIT').write_text('d16014b\n')
    (root / 'a').write_bytes(b'known')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'source_commit':'d16014b',
                                    'files':{'a':hashlib.sha256(b'known').hexdigest()}}))
    return root, manifest


def test_snapshot_rejects_modified_missing_extra_and_symlinks(tmp_path):
    root, manifest = fixture_snapshot(tmp_path)
    mod.verify_snapshot(root, manifest)
    (root / 'a').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'): mod.verify_snapshot(root, manifest)
    (root / 'a').unlink()
    with pytest.raises(ValueError, match='missing'): mod.verify_snapshot(root, manifest)
    (root / 'a').write_bytes(b'known')
    (root / 'extra').write_text('bad')
    with pytest.raises(ValueError, match='unexpected'): mod.verify_snapshot(root, manifest)
    (root / 'extra').unlink()
    (root / 'symlink').symlink_to(root / 'a')
    with pytest.raises(ValueError, match='symlink'): mod.verify_snapshot(root, manifest)


def test_snapshot_rejects_wrong_commit(tmp_path):
    root, manifest = fixture_snapshot(tmp_path)
    (root / 'SOURCE_COMMIT').write_text('wrong')
    with pytest.raises(ValueError, match='commit'): mod.verify_snapshot(root, manifest)


def test_driver_rejects_changed_script(tmp_path):
    driver, entry = tmp_path / 'driver', tmp_path / 'entry'
    driver.write_text('wrong'); entry.write_text('wrong')
    with pytest.raises(ValueError, match='driver'): mod.verify_driver(driver, entry)


def test_rejects_missing_runtime(tmp_path):
    with pytest.raises(ValueError, match='runtime path missing'):
        mod.verify_paths(tmp_path / 'python', tmp_path / 'megatron', tmp_path / 'causal', tmp_path / 'flash')
