"""Pinned DCP writer preserves native load semantics and bounded staging lifetime."""
import gc
import weakref

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.distributed.checkpoint.filesystem as fs

from qwen_sft.megatron.flash_next import streaming_dcp as mod


def _save(path, state, writer_type):
    dcp.save(state, storage_writer=writer_type(path))


def _load(path, state):
    dcp.load(state, checkpoint_id=path)
    return state


def test_native_compatible_roundtrip_cpu_views_and_optimizer_state(tmp_path):
    base = torch.arange(128, dtype=torch.float32)
    value = base[::2]
    state = {'model': {'view': value, 'weight': torch.arange(21, dtype=torch.bfloat16).reshape(3, 7)},
             'optimizer': {'0': {'master': torch.arange(11, dtype=torch.float32),
                                 'exp_avg': torch.full((11,), .125),
                                 'exp_avg_sq': torch.full((11,), .25), 'step': torch.tensor(9.)}},
             'rng': {'step': 9, 'name': 'sample'}}
    path = tmp_path / 'stream'
    _save(path, state, mod.StreamingFileSystemWriter)
    target = {'model': {'view': torch.empty_like(value), 'weight': torch.empty((3, 7), dtype=torch.bfloat16)},
              'optimizer': {'0': {'master': torch.empty(11), 'exp_avg': torch.empty(11),
                                  'exp_avg_sq': torch.empty(11), 'step': torch.tensor(0.)}},
              'rng': {'step': 0, 'name': ''}}
    _load(path, target)
    for key in state['model']:
        assert torch.equal(target['model'][key], state['model'][key])
    for key in state['optimizer']['0']:
        assert torch.equal(target['optimizer']['0'][key], state['optimizer']['0'][key])
    assert target['rng'] == state['rng']


def test_written_cpu_clones_are_not_retained_until_end_of_rank_file(tmp_path, monkeypatch):
    base = [torch.arange(16384, dtype=torch.float32) for _ in range(24)]
    state = {f'v{i}': a[::2] for i, a in enumerate(base)}
    original = fs._write_item
    refs, alive = [], []
    def track(*args, **kwargs):
        tensor = args[2]
        if isinstance(tensor, torch.Tensor):
            gc.collect()
            alive.append(sum(ref() is not None for ref in refs))
            refs.append(weakref.ref(tensor))
        return original(*args, **kwargs)
    monkeypatch.setattr(fs, '_write_item', track)
    _save(tmp_path / 'stream', state, mod.StreamingFileSystemWriter)
    stream_alive = max(alive)
    refs.clear(); alive.clear()
    _save(tmp_path / 'native', state, fs.FileSystemWriter)
    native_alive = max(alive)
    assert native_alive >= 20
    assert stream_alive <= 2


def test_fsync_failure_cannot_publish_dcp_metadata(tmp_path, monkeypatch):
    def fail_fsync(_fd):
        raise OSError('injected fsync failure')
    monkeypatch.setattr(mod.os, 'fsync', fail_fsync)
    path = tmp_path / 'fail'
    with pytest.raises(dcp.CheckpointException):
        _save(path, {'value': torch.arange(64)}, mod.StreamingFileSystemWriter)
    assert not (path / '.metadata').exists()


def test_pinned_guard_and_unsupported_modes_fail_closed(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        mod.StreamingFileSystemWriter(tmp_path / 'threads', thread_count=2)
    with pytest.raises(ValueError):
        mod.StreamingFileSystemWriter(tmp_path / 'nosync', sync_files=False)
    with pytest.raises(ValueError):
        mod.StreamingFileSystemWriter(tmp_path / 'other', serialization_format=fs.SerializationFormat.SAFETENSORS)
    monkeypatch.setattr(mod, '_TORCH_FILESYSTEM_SHA256', '0' * 64)
    with pytest.raises(RuntimeError, match='unsupported PyTorch'):
        mod.StreamingFileSystemWriter(tmp_path / 'version')


def test_scope_does_not_change_global_torch_and_restores_on_exception():
    from types import SimpleNamespace
    checkpointing = SimpleNamespace(__file__='ignored', torch=torch)
    # This verifies scope isolation, not the separately covered source guard.
    original_guard = mod._validate_pinned
    try:
        mod._validate_pinned = lambda *_: None
        with pytest.raises(RuntimeError, match='test exception'):
            with mod.scoped_streaming_writer(checkpointing):
                assert checkpointing.torch.distributed.checkpoint.FileSystemWriter is mod.StreamingFileSystemWriter
                assert checkpointing.torch.zeros is torch.zeros
                assert dcp.FileSystemWriter is fs.FileSystemWriter
                raise RuntimeError('test exception')
        assert checkpointing.torch is torch
        assert dcp.FileSystemWriter is fs.FileSystemWriter
    finally:
        mod._validate_pinned = original_guard


def _distributed_save_load_worker(rank, init_file, checkpoint, status_dir, mode):
    import json
    from datetime import timedelta
    from pathlib import Path
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2,
                            timeout=timedelta(seconds=10))
    status = {'rank': rank}
    try:
        mesh = init_device_mesh('cpu', (2,))
        local = torch.arange(rank * 32, (rank + 1) * 32, dtype=torch.float32)
        dtensor = DTensor.from_local(local.clone() if mode == 'save' else torch.empty_like(local),
                                     mesh, [Shard(0)])
        values = torch.arange(20, dtype=torch.float32) + rank * 100
        if mode != 'save':
            values = torch.empty_like(values)
        state = {'model': {'weight': dtensor}, 'optimizer': {str(rank): {'master': values}}}
        if mode == 'save':
            dcp.save(state, storage_writer=mod.StreamingFileSystemWriter(checkpoint))
        else:
            dcp.load(state, checkpoint_id=checkpoint)
            assert torch.equal(state['model']['weight'].to_local(), local)
            assert torch.equal(state['optimizer'][str(rank)]['master'], torch.arange(20, dtype=torch.float32) + rank * 100)
        status['state'] = 'ok'
    except BaseException as exc:
        status.update(state='error', message=f'{type(exc).__name__}: {exc}')
    finally:
        dist.destroy_process_group()
    Path(status_dir, f'{rank}.json').write_text(json.dumps(status))


def _run_distributed(tmp_path, name, checkpoint, mode):
    import json
    import torch.multiprocessing as mp
    run = tmp_path / name
    run.mkdir()
    statuses = run / 'statuses'
    statuses.mkdir()
    mp.start_processes(_distributed_save_load_worker,
                       args=(str(run / 'rdzv'), str(checkpoint), str(statuses), mode),
                       nprocs=2, join=True, start_method='fork')
    return [json.loads((statuses / f'{r}.json').read_text()) for r in range(2)]


def test_two_rank_new_process_restore_and_truncated_file_failure(tmp_path):
    path = tmp_path / 'checkpoint'
    assert all(x['state'] == 'ok' for x in _run_distributed(tmp_path, 'save', path, 'save'))
    assert (path / '.metadata').is_file()
    assert all(x['state'] == 'ok' for x in _run_distributed(tmp_path, 'restore', path, 'load'))
    data_file = next(path.glob('*.distcp'))
    with data_file.open('r+b') as stream:
        stream.truncate(8)
    results = _run_distributed(tmp_path, 'corrupted_restore', path, 'load')
    assert all(x['state'] == 'error' for x in results)


def test_streaming_setting_is_opt_in_scoped_and_fingerprinted():
    from dataclasses import replace
    from pathlib import Path
    from qwen_sft.config import load_run_settings
    root = Path(__file__).resolve().parents[2]
    base = load_run_settings(root / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    enabled = load_run_settings(root / 'configs/run/flash_next_16gpu_2k_frozen_engram_streaming_dcp.toml')
    assert not base.train.flash_streaming_dcp and enabled.train.flash_streaming_dcp
    assert enabled.fingerprint != base.fingerprint
    assert enabled == replace(base, train=replace(base.train, flash_streaming_dcp=True))
    for field, value in [('async_save', True), ('precision', 'fp8'), ('flash_streaming_dcp', 'true')]:
        with pytest.raises(ValueError):
            replace(enabled, train=replace(enabled.train, **{field: value})).validate()
    with pytest.raises(ValueError):
        replace(enabled, parallel=replace(enabled.parallel, megatron_fsdp=False)).validate()
