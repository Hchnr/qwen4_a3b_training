import hashlib
import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[2] / 'tools/flash_next_ga_overlap_admission.py'
spec = importlib.util.spec_from_file_location('flash_next_ga_overlap_admission', PATH)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def sha(value):
    return hashlib.sha256(value).hexdigest()


@pytest.fixture
def pair(tmp_path, monkeypatch):
    audit, target = tmp_path / 'audit', tmp_path / 'target'
    source_entries = {}
    for root, config in ((audit, b'old-code'), (target, b'new-code')):
        for rel, content in (('src/qwen_sft/config.py', config), ('configs/run/base.toml', b'base')):
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            if root == audit:
                source_entries[rel] = sha(content)
    extra = target / gate.OVERLAP_RUN_CONFIG
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_bytes(b'overlap')
    monkeypatch.setattr(gate, 'AUDITED_CONFIG_SHA256', sha(b'old-code'))
    monkeypatch.setattr(gate, 'OVERLAP_CONFIG_SHA256', sha(b'new-code'))
    monkeypatch.setattr(gate, 'OVERLAP_RUN_CONFIG_SHA256', sha(b'overlap'))
    return audit, target, source_entries


def test_reviewed_one_file_addition_and_pinned_code_pass(pair):
    gate.compare_overlap_configs(*pair)


@pytest.mark.parametrize('rel,content', [
    ('src/qwen_sft/config.py', b'altered-code'),
    ('configs/run/base.toml', b'altered-original-config'),
    (gate.OVERLAP_RUN_CONFIG, b'altered-overlap-config'),
    ('configs/run/unexpected.toml', b'extra-config'),
])
def test_any_unreviewed_target_change_fails(pair, rel, content):
    audit, target, source_entries = pair
    (target / rel).write_bytes(content)
    with pytest.raises(ValueError):
        gate.compare_overlap_configs(audit, target, source_entries)


def test_config_symlink_is_rejected(pair):
    audit, target, source_entries = pair
    path = target / gate.OVERLAP_RUN_CONFIG
    path.unlink()
    path.symlink_to(audit / 'configs/run/base.toml')
    with pytest.raises(ValueError):
        gate.compare_overlap_configs(audit, target, source_entries)


def test_audit_source_manifest_is_required(pair):
    audit, target, source_entries = pair
    source_entries['src/qwen_sft/config.py'] = sha(b'spoof')
    with pytest.raises(ValueError, match='audited or candidate config.py'):
        gate.compare_overlap_configs(audit, target, source_entries)


def test_only_ga4_allowed(tmp_path):
    with pytest.raises(ValueError, match='requires GA4'):
        gate.check(tmp_path, tmp_path, '', ['', ''], 2)
