"""CPU contracts for weighted audit environment and bounded launch."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
LAUNCH = ROOT / 'tools/flash_next_weighted_audit_launch.py'
spec = importlib.util.spec_from_file_location('weighted_audit_launch', LAUNCH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_scrubs_inherited_distributed_environment():
    names = ('PET_STALE', 'TORCHELASTIC_RUN_ID', 'RANK', 'RANK_X', 'WORLD_SIZE',
             'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK', 'GROUP_WORLD_SIZE',
             'MASTER_ADDR', 'MASTER_PORT', 'ROLE_RANK', 'NODE_RANK')
    result = module.clean_env({**{key: 'stale' for key in names},
                               'CUDA_VISIBLE_DEVICES': '7', 'USER_SENTINEL': 'keep'}, ROOT)
    assert not any(key in result for key in names)
    assert result['CUDA_VISIBLE_DEVICES'] == ''
    assert result['USER_SENTINEL'] == 'keep'
    assert result['OMP_NUM_THREADS'] == '1'


def test_dry_run_does_not_inherit_rank_or_start_process(tmp_path):
    env = {**os.environ, 'RANK': '123', 'WORLD_SIZE': '999', 'LOCAL_RANK': '7',
           'MASTER_ADDR': 'stale.invalid', 'MASTER_PORT': '1', 'PET_NOISE': 'stale',
           'TORCHELASTIC_RUN_ID': 'stale'}
    output = tmp_path / 'unused.log'
    result = subprocess.run([sys.executable, str(LAUNCH), '--snapshot', str(ROOT), '--python', sys.executable,
                             '--node-rank', '1', '--master-addr', 'example.invalid', '--master-port', '17019',
                             '--output', str(output), '--dry-run'], env=env, capture_output=True,
                            text=True, check=True, timeout=15)
    data = json.loads(result.stdout)
    assert data['status'] == 'DRY_RUN'
    assert data['inherited_distributed_variables'] == []
    assert data['cuda_visible_devices'] == ''
    assert data['argv'][0] == str(Path(sys.executable).absolute())
    assert '--node-rank=1' in data['argv'] and '--master-addr=example.invalid' in data['argv']
    assert '--master-port=17019' in data['argv']
    assert not output.exists()


def test_bounded_launch_fails_closed_on_timeout(tmp_path):
    output = tmp_path / 'timeout.log'
    code = module._run_same_session_probe([sys.executable, '-c', 'import time; time.sleep(30)'],
                      module.clean_env(os.environ, ROOT), output, timeout_seconds=1)
    assert code == 124
    assert output.is_file()


def test_contaminated_env_runs_real_two_rank_gloo_contract(tmp_path):
    env = {**os.environ, 'RANK': '123', 'WORLD_SIZE': '999', 'LOCAL_RANK': '7',
           'MASTER_ADDR': 'stale.invalid', 'MASTER_PORT': '1', 'PET_NOISE': 'stale',
           'TORCHELASTIC_RUN_ID': 'stale'}
    output = tmp_path / 'real-gloo.log'
    contract = ROOT / 'tests/contract/test_flash_next_weighted_global_denominator.py'
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               '--nproc-per-node=2', str(contract)]
    assert module._run_same_session_probe(command, module.clean_env(env, ROOT), output, timeout_seconds=60) == 0


def test_interruption_releases_same_session_child(tmp_path):
    output = tmp_path / 'interrupt.log'
    driver = (
        'import importlib.util,os,pathlib,sys; '
        f's=importlib.util.spec_from_file_location("audit_launch",{str(LAUNCH)!r}); '
        'm=importlib.util.module_from_spec(s);s.loader.exec_module(m); '
        'cmd=[sys.executable,"-c","import os,time; print(os.getpid(),flush=True);time.sleep(30)"]; '
        f'sys.exit(m._run_same_session_probe(cmd,os.environ,pathlib.Path({str(output)!r}),60))'
    )
    proc = subprocess.Popen([sys.executable, '-c', driver])
    try:
        until = time.monotonic() + 10
        while (not output.exists() or not output.read_text().strip()) and time.monotonic() < until:
            time.sleep(0.05)
        child = int(output.read_text().strip())
        proc.terminate()
        assert proc.wait(timeout=10) == 143
        assert not Path(f'/proc/{child}').exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _subreaper_driver(output, command, timeout=30):
    return (
        'import importlib.util,json,os,pathlib,sys; '
        f's=importlib.util.spec_from_file_location("audit_launch",{str(LAUNCH)!r}); '
        'm=importlib.util.module_from_spec(s);s.loader.exec_module(m); '
        f'code,report=m._run_subreaped({command!r},os.environ,pathlib.Path({str(output)!r}),'
        f'{timeout},grace_seconds=.3,drain_seconds=10); '
        'print(json.dumps(report),flush=True);sys.exit(code)'
    )


def test_subreaper_runs_real_torchrun_and_reaps_workers(tmp_path):
    output = tmp_path / 'real-reaper.log'
    contract = ROOT / 'tests/contract/test_flash_next_weighted_global_denominator.py'
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               '--nproc-per-node=2', str(contract)]
    env = module.clean_env(os.environ, ROOT)
    result = subprocess.run([sys.executable, '-c', _subreaper_driver(output, command, 60)],
                            env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, (result.stdout, result.stderr, output.read_text())
    assert json.loads(result.stdout)['tree_empty_echild'] is True


def test_subreaper_timeout_reaps_detached_grandchild(tmp_path):
    output = tmp_path / 'detached.log'
    child_code = 'import os,time;print(os.getpid(),flush=True);time.sleep(30)'
    parent_code = ('import subprocess,sys,time;'
                   f'subprocess.Popen([sys.executable,"-c",{child_code!r}],start_new_session=True);'
                   'time.sleep(30)')
    command = [sys.executable, '-c', parent_code]
    result = subprocess.run([sys.executable, '-c', _subreaper_driver(output, command, 1)],
                            capture_output=True, text=True, timeout=20)
    report = json.loads(result.stdout)
    assert result.returncode == 124
    assert report['tree_empty_echild'] is True and report['timed_out'] is True
    child = int(output.read_text().strip())
    assert not Path(f'/proc/{child}').exists()


def test_subreaper_reaps_successful_zombie_without_false_failure(tmp_path):
    output = tmp_path / 'detached-zombie.log'
    # Avoid subprocess.Popen destructors: fork and leave a real zombie.
    parent_code = """import os, pathlib, time
pid = os.fork()
if pid == 0:
    os.setsid()
    os._exit(0)
deadline = time.monotonic() + 5
while time.monotonic() < deadline:
    stat = pathlib.Path(f'/proc/{pid}/stat').read_text()
    if stat[stat.rfind(')') + 2:].split()[0] == 'Z':
        break
    time.sleep(.01)
else:
    os._exit(3)
print(pid, flush=True)
os._exit(0)
"""
    command = [sys.executable, '-c', parent_code]
    result = subprocess.run([sys.executable, '-c', _subreaper_driver(output, command, 10)],
                            capture_output=True, text=True, timeout=20)
    report = json.loads(result.stdout)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert report['tree_empty_echild'] is True
    assert report['adopted_children_reaped'] == 1
    assert report['adopted_abnormal_exits'] == 0
    assert report['adopted_children_signalled'] == 0
    assert not Path(f'/proc/{int(output.read_text().strip())}').exists()


def test_subreaper_allows_adopted_child_to_finish_during_grace(tmp_path):
    output = tmp_path / 'detached-clean.log'
    parent_code = """import os, time
pid = os.fork()
if pid == 0:
    os.setsid()
    time.sleep(.1)
    os._exit(0)
print(pid, flush=True)
os._exit(0)
"""
    command = [sys.executable, '-c', parent_code]
    result = subprocess.run([sys.executable, '-c', _subreaper_driver(output, command, 10)],
                            capture_output=True, text=True, timeout=20)
    report = json.loads(result.stdout)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert report['tree_empty_echild'] and report['adopted_children_reaped'] == 1
    assert report['adopted_abnormal_exits'] == report['adopted_children_signalled'] == 0
    assert not Path(f'/proc/{int(output.read_text().strip())}').exists()


def test_subreaper_rejects_success_with_detached_leftover(tmp_path):
    output = tmp_path / 'detached-orphan.log'
    child_code = 'import os,time;print(os.getpid(),flush=True);time.sleep(30)'
    # A pipe handshake guarantees the child started before the parent exits.
    parent_code = ('import subprocess,sys;'
                   f'p=subprocess.Popen([sys.executable,"-c",{child_code!r}],'
                   'start_new_session=True,stdout=subprocess.PIPE,text=True);'
                   'print(p.stdout.readline().strip(),flush=True)')
    command = [sys.executable, '-c', parent_code]
    result = subprocess.run([sys.executable, '-c', _subreaper_driver(output, command, 10)],
                            capture_output=True, text=True, timeout=20)
    report = json.loads(result.stdout)
    assert result.returncode == 1
    assert report['tree_empty_echild'] is True and report['adopted_children_signalled'] >= 1
    assert not Path(f'/proc/{int(output.read_text().strip())}').exists()


def test_subreaper_signal_reaps_detached_grandchild(tmp_path):
    output = tmp_path / 'detached-interrupt.log'
    child_code = 'import os,time;print(os.getpid(),flush=True);time.sleep(30)'
    parent_code = ('import subprocess,sys,time;'
                   f'subprocess.Popen([sys.executable,"-c",{child_code!r}],start_new_session=True);'
                   'time.sleep(30)')
    command = [sys.executable, '-c', parent_code]
    proc = subprocess.Popen([sys.executable, '-c', _subreaper_driver(output, command)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        until = time.monotonic() + 10
        while (not output.exists() or not output.read_text().strip()) and time.monotonic() < until:
            time.sleep(.05)
        child = int(output.read_text().strip())
        proc.terminate()
        stdout, stderr = proc.communicate(timeout=15)
        assert proc.returncode == 143, stderr
        assert json.loads(stdout)['tree_empty_echild'] is True
        assert not Path(f'/proc/{child}').exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_audit_itself_rejects_visible_gpu_before_distributed_init():
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'PYTHONPATH': str(ROOT / 'src')}
    script = ROOT / 'tools/flash_next_weighted_data_audit.py'
    result = subprocess.run([sys.executable, str(script), '--config', '/tmp/unused.toml'],
                            env=env, capture_output=True, text=True, timeout=30)
    data = json.loads(result.stdout)
    assert result.returncode != 0 and data['status'] == 'INCOMPLETE'
    assert data['error_type'] == 'ValueError'
