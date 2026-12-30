"""Chunked CE remains a fresh, node-local diagnostic with WORLD identity."""
import copy
from dataclasses import replace
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_sft.config import load_run_settings
from qwen_sft import train

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml'


def test_chunked_ce_disabled_and_restricted_to_flash_next_local_tp1():
    settings = load_run_settings(CONFIG)
    local = SimpleNamespace(local_output=True)
    assert train._diagnostic_chunked_ce_rows(settings, None, {}) is None
    assert train._diagnostic_chunked_ce_rows(settings, local, {'QWEN_FLASH_CE_CHUNK_TOKENS': '64'}) == 64
    for bad in ('0', '', '-1', '16385', 'x'):
        with pytest.raises(ValueError):
            train._diagnostic_chunked_ce_rows(settings, local, {'QWEN_FLASH_CE_CHUNK_TOKENS': bad})
    for changed, diagnostic in ((settings, None), (settings, SimpleNamespace(local_output=False)),
                                (replace(settings, parallel=replace(settings.parallel, tp=2)), local),
                                (SimpleNamespace(model=SimpleNamespace(is_flash_next=False)), local)):
        with pytest.raises(ValueError, match='local no-save Flash-Next TP1'):
            train._diagnostic_chunked_ce_rows(changed, diagnostic, {'QWEN_FLASH_CE_CHUNK_TOKENS': '64'})


def test_enabled_ce_is_bound_into_cli_run_snapshot(tmp_path, monkeypatch):
    init, proof, out = tmp_path / 'init', tmp_path / 'proof', tmp_path / 'out'
    init.mkdir(); proof.write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(CONFIG), '--out', str(out), '--init', str(init),
        '--import-proof', str(proof), '--no-checkpoint', '--memory-diagnostic', '--diagnostic-local-output',
        '--stop-after-step', '60'])
    for key, value in {'RANK': '0', 'WORLD_SIZE': '16', 'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '8'}.items():
        monkeypatch.setenv(key, value)
    for key in ('QWEN_FLASH_MFU_WINDOW', 'QWEN_FLASH_MFU_SESSION', 'QWEN_FLASH_QSA_DENSE_IMPLICIT',
                'QWEN_FLASH_CE_CHUNK_TOKENS'):
        monkeypatch.delenv(key, raising=False)
    # This test isolates the CLI wiring; the actual dense-implicit contract is tested separately.
    monkeypatch.setitem(sys.modules, 'qwen_sft.megatron.flash_next.qsa_native',
                        SimpleNamespace(dense_implicit_enabled=lambda: False))
    snapshots = []
    def snapshot(*_):
        value = {'test': 'snapshot'}
        snapshots.append(value)
        return value
    monkeypatch.setattr(train, '_run_snapshot', snapshot)
    def reached():
        raise RuntimeError('reached preflight')
    monkeypatch.setattr(train, '_verify_megatron', reached)
    with pytest.raises(RuntimeError, match='reached preflight'):
        train.main()
    assert 'flash_chunked_ce_rows' not in snapshots[-1]
    monkeypatch.setenv('QWEN_FLASH_CE_CHUNK_TOKENS', '64')
    with pytest.raises(RuntimeError, match='reached preflight'):
        train.main()
    assert snapshots[-1]['flash_chunked_ce_rows'] == 64


def test_world_identity_rejects_different_ce_settings(tmp_path, monkeypatch):
    import torch.distributed as dist
    from qwen_sft.megatron.flash_next import memory_diagnostic as module

    init = tmp_path / 'init'; init.mkdir()
    proof = tmp_path / 'proof'; proof.write_text('proof')
    output = tmp_path / 'out'
    monkeypatch.setenv('LOCAL_RANK', '0'); monkeypatch.setenv('LOCAL_WORLD_SIZE', '1')
    monkeypatch.setattr(module.socket, 'gethostname', lambda: 'node0')
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(dist, 'get_world_size', lambda: 2)
    snapshot = {'flash_chunked_ce_rows': 64}
    def gather(out, value):
        other = copy.deepcopy(value)
        other.update(rank=1, host='node1')
        other_snapshot = {'flash_chunked_ce_rows': 128}
        payload = {'snapshot': other_snapshot, 'init': str(init.resolve(strict=True)),
                   'proof_sha256': hashlib.sha256(proof.read_bytes()).hexdigest(),
                   'output': str(output.resolve())}
        canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        other['identity'] = hashlib.sha256(canonical.encode()).hexdigest()
        out[:] = [value, other]
    monkeypatch.setattr(dist, 'all_gather_object', gather)
    with pytest.raises(RuntimeError, match='differ across WORLD'):
        module.verify_local_diagnostic_world([object()], snapshot=snapshot, init=init, proof=proof, output=output)
