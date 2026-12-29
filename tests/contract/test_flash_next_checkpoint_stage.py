"""Unverified native import checkpoint staging never overwrites or certifies."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch.distributed as dist

pytest.importorskip('megatron.bridge.conversion.checkpoint')
from megatron.bridge.conversion import checkpoint as native_checkpoint

from qwen_sft.megatron.flash_next.checkpoint_stage import STATE_NAME, stage_unverified_checkpoint


@pytest.fixture
def group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def report(source):
    return {'status': 'IMPORTED_UNPUBLISHED', 'hf_source': str(source), 'source_keys': 6, 'mtp_keys': 1}


def test_success_is_explicitly_unverified(group, tmp_path, monkeypatch):
    source = tmp_path / 'hf'
    source.mkdir()
    target = tmp_path / 'checkpoint'
    calls = []

    def save(models, root, **kwargs):
        calls.append((models, root, kwargs))
        assert json.loads((root / STATE_NAME).read_text())['status'] == 'IN_PROGRESS'
        (root / 'mock-native-tracker').write_text('0')

    monkeypatch.setattr(native_checkpoint, 'save_megatron_model', save)
    model = object()
    result = stage_unverified_checkpoint([model], target, report(source), minimum_free_bytes=1)
    state = json.loads((target / STATE_NAME).read_text())
    assert result == target and state['status'] == 'UNVERIFIED' and state['training_use'] == 'FORBIDDEN'
    assert state['import'] == report(source)
    assert calls == [([model], target, {'hf_tokenizer_path': None, 'low_memory_save': False})]


def test_failed_save_remains_in_progress(group, tmp_path, monkeypatch):
    source = tmp_path / 'hf'
    source.mkdir()
    target = tmp_path / 'checkpoint'

    def fail(*_args, **_kwargs):
        raise OSError('injected checkpoint failure')

    monkeypatch.setattr(native_checkpoint, 'save_megatron_model', fail)
    with pytest.raises(OSError, match='injected checkpoint failure'):
        stage_unverified_checkpoint([object()], target, report(source), minimum_free_bytes=1)
    assert json.loads((target / STATE_NAME).read_text())['status'] == 'IN_PROGRESS'


def test_existing_path_is_untouched(group, tmp_path, monkeypatch):
    source = tmp_path / 'hf'
    source.mkdir()
    target = tmp_path / 'existing'
    target.mkdir()
    sentinel = target / 'sentinel'
    sentinel.write_text('preserve')
    monkeypatch.setattr(native_checkpoint, 'save_megatron_model', lambda *_a, **_k: pytest.fail('must not save'))
    with pytest.raises(RuntimeError, match='staging preflight failed'):
        stage_unverified_checkpoint([object()], target, report(source), minimum_free_bytes=1)
    assert sentinel.read_text() == 'preserve' and sorted(path.name for path in target.iterdir()) == ['sentinel']


def test_refuses_checkpoint_inside_hf_source(group, tmp_path, monkeypatch):
    source = tmp_path / 'hf'
    source.mkdir()
    target = source / 'checkpoint'
    monkeypatch.setattr(native_checkpoint, 'save_megatron_model', lambda *_a, **_k: pytest.fail('must not save'))
    with pytest.raises(RuntimeError, match='outside the source snapshot'):
        stage_unverified_checkpoint([object()], target, report(source), minimum_free_bytes=1)
    assert not target.exists()


@pytest.mark.parametrize('mode', ['rank_error', 'different_report'])
def test_two_ranks_reject_inconsistent_staging_before_creating_output(tmp_path, mode):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    for key in tuple(env):
        if key.startswith(('PET_', 'TORCHELASTIC_')) or key in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
            'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(key)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve()), str(tmp_path), mode], env=env, check=True, timeout=180)


def run_distributed(root, mode):
    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        source = root / 'hf'
        if rank == 0:
            source.mkdir()
        dist.barrier()
        target = root / 'checkpoint'
        details = report(source)
        minimum_free = 1
        if rank == 1 and mode == 'rank_error':
            minimum_free = 0
        if rank == 1 and mode == 'different_report':
            details['source_keys'] += 1
        message = 'staging preflight failed' if mode == 'rank_error' else 'arguments differ'
        with pytest.raises(RuntimeError, match=message):
            stage_unverified_checkpoint([object()], target, details, minimum_free_bytes=minimum_free)
        assert not target.exists()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_distributed(Path(sys.argv[1]), sys.argv[2])
