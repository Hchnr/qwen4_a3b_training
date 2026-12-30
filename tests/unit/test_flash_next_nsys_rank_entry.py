import importlib.util
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


PATH = Path(__file__).resolve().parents[2] / 'tools/flash_next_nsys_rank_entry.py'
spec = importlib.util.spec_from_file_location('flash_next_nsys_rank_entry', PATH)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def env(directory, rank=0):
    return {'RANK': str(rank), 'LOCAL_RANK': str(rank % 8), 'WORLD_SIZE': '16',
            'FLASH_NSYS_OUTPUT_DIR': str(directory)}


@pytest.fixture
def local_tmp():
    with tempfile.TemporaryDirectory(prefix='flash-nsys-test-', dir='/tmp') as directory:
        yield Path(directory)


def test_only_rank_zero_selects_bounded_nsys(local_tmp):
    tmp_path = local_tmp
    tmp_path.chmod(0o700)
    cmd, output_env = entry.command(env(tmp_path), '/python', '/probe')
    assert cmd[-2:] == ['/python', '/probe']
    assert '--trace=cuda,nvtx,nccl' in cmd
    assert '--capture-range=nvtx' in cmd and '--nvtx-capture=flash.train_step' in cmd
    assert '--capture-range-end=stop' in cmd and '--kill=none' in cmd
    assert '--duration=75' in cmd and '--discard-environment=true' in cmd
    assert output_env['FLASH_PERF_NVTX'] == '1'
    for rank in range(1, 16):
        cmd, output_env = entry.command(env(tmp_path, rank), '/python', '/probe')
        assert cmd == ['/python', '/probe']
        assert output_env['FLASH_PERF_NVTX'] == '0'


def test_rank_zero_output_is_private_and_unique(local_tmp):
    tmp_path = local_tmp
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError):
        entry.command(env(tmp_path), '/python', '/probe')
    tmp_path.chmod(0o700)
    (tmp_path / 'rank0.nsys-rep').write_text('old')
    with pytest.raises(FileExistsError):
        entry.command(env(tmp_path), '/python', '/probe')
    with pytest.raises(ValueError):
        entry.command({**env(tmp_path), 'LOCAL_RANK': '1'}, '/python', '/probe')


def test_actual_subprocess_preserves_training_failure(local_tmp):
    tmp_path = local_tmp
    tmp_path.chmod(0o700)
    probe = tmp_path / 'probe.py'
    probe.write_text('import sys\nsys.exit(7)\n')
    fake = tmp_path / 'nsys'
    fake.write_text('#!/usr/bin/python3\nimport os,sys\nos.execv(sys.argv[-2], sys.argv[-2:])\n')
    fake.chmod(0o700)
    for rank in (0, 1):
        cmd, child_env = entry.command(env(tmp_path, rank), sys.executable, str(probe), str(fake))
        result = subprocess.run(cmd, env={**os.environ, **child_env}, timeout=10, check=False)
        assert result.returncode == 7


def test_snapshot_preserves_source_and_changes_only_entry(tmp_path):
    source = tmp_path / 'base'
    source.mkdir()
    (source / 'src').mkdir()
    original = {'src/model.py': b'model unchanged\n',
                'train_node.sh': b'"$run/tools/flash_next_perf_probe.py" --config\n'}
    for name, data in original.items():
        (source / name).write_bytes(data)
    manifest = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
                       for name, data in sorted(original.items())).encode()
    (source / 'source.sha256').write_bytes(manifest)
    wrapper = tmp_path / 'wrapper.py'
    wrapper.write_text('wrapper\n')
    prep_path = PATH.with_name('flash_next_prepare_nsys_snapshot.py')
    prep_spec = importlib.util.spec_from_file_location('nsys_prep', prep_path)
    prep = importlib.util.module_from_spec(prep_spec)
    prep_spec.loader.exec_module(prep)
    target = tmp_path / 'new'
    prep.prepare(source, target, wrapper, hashlib.sha256(manifest).hexdigest())
    assert (target / 'src/model.py').read_bytes() == original['src/model.py']
    assert b'flash_next_nsys_rank_entry.py' in (target / 'train_node.sh').read_bytes()
    assert (target / 'tools/flash_next_nsys_rank_entry.py').read_text() == 'wrapper\n'
    with pytest.raises(ValueError):
        prep.prepare(source, target, wrapper, hashlib.sha256(manifest).hexdigest())
