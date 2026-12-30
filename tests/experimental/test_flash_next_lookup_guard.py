"""Process isolation, launcher environment and flock lifecycle contracts."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

GUARD = Path(__file__).resolve().parents[2] / 'tools/experimental/flash_next_lookup_node_guard.py'


def tree(tmp_path):
    (tmp_path / 'src').mkdir()
    (tmp_path / 'run').mkdir()
    (tmp_path / 'locks').mkdir()
    return [sys.executable, str(GUARD), '--root', str(tmp_path), '--lock-root', str(tmp_path / 'locks')]


def test_lock_conflict_fails_before_workload(tmp_path):
    cmd = tree(tmp_path)
    lock_path = tmp_path / 'locks/flash-b759-pin-micro.gpu7.lock'
    workload = tmp_path / 'never.py'
    marker = tmp_path / 'started'
    workload.write_text(f'open({str(marker)!r}, "w").close()\n')
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = subprocess.run(cmd + ['--mode', 'mock', '--mock-script', str(workload)],
                             capture_output=True, text=True, timeout=10)
        assert run.returncode == 2 and 'LOCK_BUSY' in run.stdout
        assert not marker.exists()


def test_reaped_descendant_before_lock_release(tmp_path):
    cmd = tree(tmp_path)
    workload = tmp_path / 'fork.py'
    workload.write_text('import os, time\nif os.fork() == 0:\n time.sleep(4)\n os._exit(0)\n')
    proc = subprocess.Popen(cmd + ['--mode', 'mock', '--mock-script', str(workload)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().startswith('LOCKS_ACQUIRED 57')
        assert proc.stdout.readline().strip() == 'WORKLOAD_EXIT 0'
        lock = (tmp_path / 'locks/flash-b759-pin-micro.gpu7.lock').open('w')
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise AssertionError('lock released before descendant exited')
            out, err = proc.communicate(timeout=15)
            assert proc.returncode == 0, (out, err)
            assert 'ECHILD' in out and 'MOCK_COMPLETE' in out
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            lock.close()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_local4_ignores_inherited_distributed_environment(tmp_path):
    cmd = tree(tmp_path)
    contract = tmp_path / 'run/flash_next_frozen_lookup_device_contract.py'
    contract.write_text('''import os\nimport torch.distributed as d\nassert os.environ.get("QWEN_SENTINEL") == "must-survive"\nassert os.environ.get("KEEP_THIS_ENV") == "kept"\nd.init_process_group("gloo")\nassert d.get_world_size() == 4\nprint(f"rank {d.get_rank()}: gloo frozen host lookup A/A and A/B PASS", flush=True)\nd.barrier()\nd.destroy_process_group()\n''')
    env = os.environ.copy()
    env.update(WORLD_SIZE='2', RANK='0', MASTER_ADDR='invalid.example', MASTER_PORT='12345',
               QWEN_SENTINEL='must-survive', KEEP_THIS_ENV='kept')
    run = subprocess.run(cmd + ['--mode', 'cpu-contract'], env=env, text=True,
                         capture_output=True, timeout=60)
    assert run.returncode == 0, (run.stdout, run.stderr, (tmp_path / 'run/cpu-contract.log').read_text())
    assert 'ECHILD' in run.stdout and 'PRE_REGISTERED_CONTRACT_PASS' in run.stdout


def test_signal_reaps_owned_group_without_touching_unrelated(tmp_path):
    cmd = tree(tmp_path)
    workload = tmp_path / 'long.py'
    marker = tmp_path / 'ready'
    workload.write_text(f'''import os, time\nif os.fork() == 0:\n time.sleep(30)\n os._exit(0)\nopen({str(marker)!r}, "w").close()\ntime.sleep(30)\n''')
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
    proc = subprocess.Popen(cmd + ['--mode', 'mock', '--mock-script', str(workload)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().startswith('LOCKS_ACQUIRED 57')
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), 'workload did not start'
        proc.terminate()
        out, err = proc.communicate(timeout=15)
        assert proc.returncode != 0 and 'ECHILD' in out, (out, err)
        assert 'interrupted:KeyboardInterrupt' in out
        assert other.poll() is None, 'unrelated process was terminated'
        with (tmp_path / 'locks/flash-b759-pin-micro.gpu7.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        other.terminate()
        other.wait(timeout=5)
