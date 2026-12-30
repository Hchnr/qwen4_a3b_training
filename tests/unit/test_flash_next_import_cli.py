"""Unverified conversion requires an explicit isolated staging launch."""

import importlib.util
import hashlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_cli_requires_explicit_unverified_staging(tmp_path):
    tool = Path(__file__).resolve().parents[2] / 'tools/flash_next_import.py'
    output = tmp_path / 'must-not-exist'
    result = subprocess.run([sys.executable, str(tool), '--run-config', str(tmp_path / 'no-config'),
                             '--output', str(output)], capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert '--stage-unverified' in result.stderr and 'training remains blocked' in result.stderr
    assert not output.exists()


def test_exclusive_reservation_does_not_overwrite_and_cleans_partial_write(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / 'tools/flash_next_import.py'
    spec = importlib.util.spec_from_file_location('flash_next_import_cli_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Dist:
        @staticmethod
        def get_rank():
            return 0

        @staticmethod
        def broadcast_object_list(_value, src):
            assert src == 0

    destination = tmp_path / 'checkpoint'
    lock, token = module._reserve_destination(Dist, destination)
    assert lock.is_file() and not destination.exists()
    with pytest.raises(RuntimeError, match='reserve'):
        module._reserve_destination(Dist, destination)
    assert lock.is_file()
    with pytest.raises(RuntimeError, match='changed ownership'):
        module._release_reservation(lock, 'wrong-token')
    assert lock.is_file()
    module._release_reservation(lock, token)
    destination.mkdir()
    with pytest.raises(RuntimeError, match='already exists'):
        module._reserve_destination(Dist, destination)
    assert destination.is_dir() and not lock.exists()
    destination.rmdir()
    monkeypatch.setattr(module.json, 'dump', lambda *_a, **_kw: (_ for _ in ()).throw(OSError('write failed')))
    with pytest.raises(RuntimeError, match='write failed'):
        module._reserve_destination(Dist, destination)
    assert not lock.exists() and not destination.exists()


def test_full_local_preflight_rejects_wrong_inputs_before_creating_output(tmp_path, monkeypatch):
    from qwen_sft import assets, config, train
    from qwen_sft.megatron.flash_next import conversion_preflight

    path = Path(__file__).resolve().parents[2] / 'tools/flash_next_import.py'
    spec = importlib.util.spec_from_file_location('flash_next_import_cli_preflight_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / 'source'
    source.mkdir()
    output = tmp_path / 'new'
    model = SimpleNamespace(is_flash_next=True, freeze_ngram_embeddings=True,
                            hf_path=source, hf_revision='pinned')
    settings = SimpleNamespace(model=model, fingerprint='correct', validate=lambda: None)
    monkeypatch.setattr(config, 'load_run_settings', lambda _: settings)
    monkeypatch.setattr(train, '_verify_megatron', lambda: tmp_path)
    monkeypatch.setattr(train, '_run_snapshot', lambda *_: {'code_sha256': 'same'})
    monkeypatch.setattr(assets, 'verify_model_assets', lambda *_: {'config': 'fixed'})
    records = {f'mtp.{i}': SimpleNamespace(dtype='BF16', size=2) for i in range(31)}
    records.update({f'other.{i}': SimpleNamespace(dtype='BF16', size=2) for i in range(1624)})
    records.update({f'buffer.{i}': SimpleNamespace(dtype='I64', size=8) for i in range(3)})
    monkeypatch.setattr(assets, 'inspect_weights', lambda _: records)
    monkeypatch.setattr(conversion_preflight, 'host_memory_preflight', lambda: {'required_bytes': 1})
    for name, value in {'WORLD_SIZE': '16', 'LOCAL_WORLD_SIZE': '8', 'RANK': '0', 'LOCAL_RANK': '0'}.items():
        monkeypatch.setenv(name, value)
    _, report = module._preflight_local('unused.toml', output)
    assert report['source_bytes'] == 3334 and not output.exists()
    model.freeze_ngram_embeddings = False
    with pytest.raises(ValueError, match='frozen Engram'):
        module._preflight_local('unused.toml', output)
    model.freeze_ngram_embeddings = True
    output.symlink_to(source / 'missing')
    with pytest.raises(ValueError, match='symbolic link'):
        module._preflight_local('unused.toml', output)
    output.unlink()
    monkeypatch.setattr(module.shutil, 'disk_usage', lambda _: SimpleNamespace(free=1))
    with pytest.raises(ValueError, match='capacity'):
        module._preflight_local('unused.toml', output)
    assert not output.exists()


@pytest.mark.parametrize('failure', [None, 'import', 'code_change'])
def test_staging_orchestration_is_unverified_and_cleans_reservation(tmp_path, monkeypatch, failure):
    pytest.importorskip('megatron.core')
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.process_groups_config import ProcessGroupCollection
    from qwen_sft import train
    from qwen_sft.megatron.flash_next import checkpoint_stage, hf_conversion, topology

    path = Path(__file__).resolve().parents[2] / 'tools/flash_next_import.py'
    spec = importlib.util.spec_from_file_location('flash_next_import_cli_orchestration_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / 'staged'
    settings = SimpleNamespace(data=SimpleNamespace(seed=1))
    snapshot = {'code_sha256': 'unchanged'}
    report = {'rank': 0, 'local_rank': 0, 'hostname': 'host0', 'gpu_uuid': 'gpu0',
              'source': '/source', 'destination': str(output), 'source_bytes': 100,
              'settings_fingerprint': 'same', 'asset_hashes': {'config': 'same'},
              'code_snapshot': snapshot, 'cli_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    monkeypatch.setenv('RANK', '0')
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(name='H100', uuid='gpu0'))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (80 * 1024**3, 80 * 1024**3))
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: True)
    monkeypatch.setattr(dist, 'init_process_group', lambda *_a, **_kw: None)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda: 16)
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(dist, 'destroy_process_group', lambda: None)
    monkeypatch.setattr(dist, 'broadcast_object_list', lambda *_a, **_kw: None)
    def gather(target, value):
        if isinstance(value, dict):
            target[:] = [{**value, 'rank': rank, 'local_rank': rank % 8,
                          'hostname': f'host{rank // 8}', 'gpu_uuid': f'gpu{rank}'} for rank in range(16)]
        else:
            target[:] = [value] * 16
    monkeypatch.setattr(dist, 'all_gather_object', gather)
    monkeypatch.setattr(parallel_state, 'initialize_model_parallel', lambda **_kw: None)
    monkeypatch.setattr(tensor_parallel, 'model_parallel_cuda_manual_seed', lambda *_: None)
    monkeypatch.setattr(ProcessGroupCollection, 'use_mpu_process_groups', lambda: object())
    monkeypatch.setattr(topology, 'validate_flash_next_import_topology',
                        lambda _: {'ep': tuple(range(8)), 'expt_dp': (0, 8)})
    monkeypatch.setattr(train, '_run_snapshot', lambda *_: {'changed': True} if failure == 'code_change' else snapshot)
    def importing(*_a, **_kw):
        if failure == 'import':
            raise RuntimeError('injected import failure')
        return [object()], {'source_tensor_bytes': 100}
    monkeypatch.setattr(hf_conversion, 'import_pinned_flash_next_model', importing)
    def staging(_models, path, _report, *, minimum_free_bytes):
        assert minimum_free_bytes == 110
        path.mkdir()
        (path / 'state').write_text('UNVERIFIED')
        return path
    monkeypatch.setattr(checkpoint_stage, 'stage_unverified_checkpoint', staging)
    if failure is None:
        module._run_after_prerequisites(settings, report, output)
        assert (output / 'state').read_text() == 'UNVERIFIED'
    else:
        with pytest.raises(RuntimeError, match='injected import failure|postflight failed'):
            module._run_after_prerequisites(settings, report, output)
        assert output.exists() == (failure == 'code_change')
        if output.exists():
            assert (output / 'state').read_text() == 'UNVERIFIED'
    assert not (tmp_path / '.staged.flash-next-reservation').exists()
