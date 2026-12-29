from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from flash_next_nsys_post_guard import exec_if_target


def env(tmp_path):
    return {'QWEN_FLASH_NSYS': '1', 'RANK': '15', 'WORLD_SIZE': '16',
            'QWEN_FLASH_NSYS_RANK': '15', 'QWEN_FLASH_NSYS_SESSION': 'ga4_probe_1',
            'QWEN_FLASH_NSYS_MARKER': str(tmp_path / 'marker.json'),
            'QWEN_FLASH_ADAMW_NVTX': '1', 'QWEN_FLASH_ADAMW_NVTX_RANK': '15',
            'GUARD_TOKEN': 'example-authentication-token'}


def test_default_off_and_non_target_do_not_exec(tmp_path):
    assert exec_if_target('qwen_sft.train', [], environ={}) is False
    e = env(tmp_path); e['RANK'] = '14'
    assert exec_if_target('qwen_sft.train', [], environ=e) is False


def test_target_exec_preserves_args_and_strips_guard_token(tmp_path):
    class Executed(Exception):
        pass
    recorded = {}
    def fake_exec(python, args, environment):
        recorded.update(python=python, args=args, environment=environment)
        raise Executed
    e = env(tmp_path)
    with pytest.raises(Executed):
        exec_if_target('qwen_sft.train', ['--literal', '$(no-shell)'], environ=e,
                       executable='/usr/bin/python3', wrapper='/tmp/rank_exec.py', execve=fake_exec)
    assert recorded['python'] == '/usr/bin/python3'
    assert recorded['args'][-6:] == ['--', '/usr/bin/python3', '-m', 'qwen_sft.train', '--literal', '$(no-shell)']
    assert recorded['environment']['RANK'] == '15'
    assert 'GUARD_TOKEN' not in recorded['environment']
    assert e['GUARD_TOKEN'] == 'example-authentication-token'


@pytest.mark.parametrize('key,value', [
    ('QWEN_FLASH_NSYS', '2'), ('QWEN_FLASH_NSYS_RANK', '-1'),
    ('QWEN_FLASH_NSYS_SESSION', 'bad;session'), ('QWEN_FLASH_NSYS_MARKER', 'relative'),
    ('QWEN_FLASH_ADAMW_NVTX', '0'), ('QWEN_FLASH_ADAMW_NVTX_RANK', '14'),
])
def test_rejects_invalid_settings(tmp_path, key, value):
    e = env(tmp_path); e[key] = value
    with pytest.raises(ValueError):
        exec_if_target('qwen_sft.train', [], environ=e, executable='/usr/bin/python3',
                       wrapper='/tmp/rank_exec.py')


def test_rejects_noncanonical_target_parent(tmp_path):
    e = env(tmp_path); e['QWEN_FLASH_NSYS_MARKER'] = str(tmp_path / '..' / 'escape')
    with pytest.raises(ValueError):
        exec_if_target('qwen_sft.train', [], environ=e, executable='/usr/bin/python3',
                       wrapper='/tmp/rank_exec.py')
