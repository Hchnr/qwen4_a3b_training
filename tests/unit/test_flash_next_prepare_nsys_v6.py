import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import flash_next_prepare_nsys_v6 as prep


def test_prepare_rejects_unknown_manifest_without_creating_destination(tmp_path):
    source = tmp_path/'base'; source.mkdir()
    (source/'source.sha256').write_text('not the fixed snapshot\n')
    out = tmp_path/'candidate'
    with pytest.raises(ValueError, match='baseline manifest'):
        prep.prepare(source, out)
    assert not out.exists()


def test_real_base_if_available_produces_short_profile_without_mfu_window(tmp_path):
    base = Path('/tmp/flash-router-ga4-v6-strict-e97a634')
    if not base.is_dir():
        pytest.skip('pinned v6 diagnostic snapshot not available')
    out=tmp_path/'candidate'
    r=prep.prepare(base,out)
    assert r['stop_after_step']==16 and r['configured_horizon']==60
    assert r['coordinator_mfu_window']=='DISABLED_SHORT_PROFILER_RUN'
    assert hashlib.sha256((out/'source.sha256').read_bytes()).hexdigest()==r['source_manifest_sha256']
    launcher=(out/'launcher.py').read_text()
    assert "env.pop('QWEN_FLASH_MFU_WINDOW', None)" in launcher
    assert "env.pop('QWEN_FLASH_MFU_SESSION', None)" in launcher
    assert "args.proof, config, token, '16']" in launcher
    proof=(out/'proof-check.py').read_text()
    assert 'stop_after_step=16' in proof and 'stop_iteration=16' in proof
    assert 'diagnostic_stop_step=16' in proof and 'callbacks = [callback]' in proof
    assert 'exec_if_target(module,args)' in (out/'rank_gate.py').read_text()
