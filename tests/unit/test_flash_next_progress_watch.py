import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

PATH = Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_progress_watch.py'
spec = importlib.util.spec_from_file_location('flash_next_progress_watch', PATH)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


def tracker(**kwargs):
    return watch.ProgressTracker(start=0, timeout=20, startup=5, io_threshold=32, gpu_threshold=10, **kwargs)


def update(obj, now, *, root=(100, 55), processes=None, log=(1, 2, 100), checkpoints=None, gpus=None, errors=(), peer_sequence=None):
    if processes is None:
        processes = {(100, 55): {'rchar': 0, 'wchar': 0}}
    processes = {identity: ({'read_bytes': 0, 'write_bytes': 0, **counts} if counts is not None else None)
                 for identity, counts in processes.items()}
    return obj.update(now=now, root=root, processes=processes, log=log,
                      checkpoints=checkpoints or {}, gpus=gpus or [], errors=errors, peer_sequence=peer_sequence)


def test_no_progress_small_io_accumulates_and_busy_cpu_is_irrelevant():
    obj = tracker()
    update(obj, 0)
    s = update(obj, 10, processes={(100, 55): {'rchar': 15, 'wchar': 0}})
    assert s['evidence'] == [] and s['io_delta']['pending_bytes'] == 15
    s = update(obj, 19, processes={(100, 55): {'rchar': 31, 'wchar': 1}})
    assert s['evidence'][0] == {'kind': 'tree_io', 'bytes': 32, 'syscall_bytes': 32, 'block_bytes': 0}
    unchanged = {(100, 55): {'rchar': 31, 'wchar': 1}}
    assert update(obj, 38, processes=unchanged)['status'] == 'OBSERVING'
    assert update(obj, 39, processes=unchanged)['status'] == 'NO_VISIBLE_PROGRESS'


def test_monotonic_not_wall_clock_and_clock_regression_rejected(monkeypatch):
    obj = tracker()
    update(obj, 0)
    monkeypatch.setattr(watch.time, 'time_ns', lambda: -10**20)
    assert update(obj, 10)['status'] == 'OBSERVING'
    monkeypatch.setattr(watch.time, 'time_ns', lambda: 10**20)
    assert update(obj, 20)['status'] == 'NO_VISIBLE_PROGRESS'
    with pytest.raises(ValueError, match='backwards'):
        update(obj, 19)


def test_log_growth_checkpoint_and_gpu_require_ownership():
    obj = tracker()
    update(obj, 0, checkpoints={(1, 5): 50})
    assert update(obj, 5, log=(1, 2, 101), checkpoints={(1, 5): 51})['evidence'] == [
        {'kind': 'train_log_growth', 'bytes': 1}, {'kind': 'exclusive_checkpoint_growth', 'bytes': 1}]
    shared = {'index': 0, 'uuid': 'GPU-X', 'own_pids': [100], 'shared': True, 'utilization_percent': 80}
    foreign = {**shared, 'own_pids': [], 'shared': False}
    assert not update(obj, 10, log=(1, 2, 101), checkpoints={(1, 5): 51}, gpus=[shared, foreign])['evidence']
    owned = {**shared, 'shared': False}
    assert update(obj, 24, log=(1, 2, 101), checkpoints={(1, 5): 51}, gpus=[owned])['evidence'][0]['kind'] == 'owned_gpu_utilization'
    assert update(obj, 44, log=(1, 2, 101), checkpoints={(1, 5): 51})['status'] == 'NO_VISIBLE_PROGRESS'


def test_pid_birth_exit_and_reuse_are_not_fabricated_progress():
    obj = tracker()
    assert update(obj, 0, root=None)['status'] == 'STARTING'
    assert update(obj, 5, root=None)['status'] == 'TARGET_NOT_STARTED'
    obj = tracker()
    update(obj, 0)
    child = {(100, 55): {'rchar': 0, 'wchar': 0}, (101, 88): {'rchar': 1000, 'wchar': 1000}}
    event = update(obj, 1, processes=child)
    assert event['evidence'] == []
    assert update(obj, 20, processes=child)['status'] == 'OBSERVATION_UNAVAILABLE'
    assert update(obj, 21, root=(100, 56), processes={})['status'] == 'TARGET_REUSED'
    assert update(obj, 22, root=None)['status'] == 'TARGET_EXITED'


def test_observation_errors_cannot_be_mistaken_for_stall():
    obj = tracker()
    update(obj, 0)
    update(obj, 10, errors=['gpu unavailable'])
    assert update(obj, 20)['status'] == 'OBSERVATION_UNAVAILABLE'
    obj = tracker()
    update(obj, 0)
    update(obj, 5, errors=['temporary error'])
    update(obj, 6, log=(1, 2, 101))
    assert update(obj, 26, log=(1, 2, 101))['status'] == 'NO_VISIBLE_PROGRESS'


def test_shared_active_gpu_cannot_be_misreported_as_stalled():
    obj = tracker()
    update(obj, 0)
    gpu = {'index': 0, 'uuid': 'GPU-X', 'own_pids': [100], 'shared': True, 'utilization_percent': 80}
    assert update(obj, 20, gpus=[gpu])['status'] == 'OBSERVATION_UNAVAILABLE'


def test_shared_checkpoint_requires_explicit_attestation(tmp_path):
    run = subprocess.run([sys.executable, str(PATH), '--pid', '1', '--train-log', str(tmp_path / 'log'),
                          '--events', str(tmp_path / 'events'), '--checkpoint-dir', str(tmp_path)],
                         capture_output=True, text=True)
    assert run.returncode != 0 and 'shared checkpoint paths' in run.stderr


def test_real_owned_process_no_progress_exits_nonzero(tmp_path):
    # This subprocess is created and cleaned up by this test; no unrelated PID is touched.
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'])
    try:
        log = tmp_path / 'train.log'
        log.write_text('waiting\n')
        events = tmp_path / 'events.jsonl'
        time.sleep(.3)
        run = subprocess.run([sys.executable, str(PATH), '--pid', str(child.pid), '--train-log', str(log),
                              '--events', str(events), '--interval-seconds', '.05', '--timeout-seconds', '.25',
                              '--io-threshold-bytes', '33554432'], capture_output=True, text=True, timeout=5)
        assert run.returncode == 1, run.stderr
        rows = [json.loads(line) for line in events.read_text().splitlines()]
        assert rows[-1]['status'] == 'NO_VISIBLE_PROGRESS'
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait(timeout=5)


def test_gpu_query_attributes_exact_processes_and_shared_devices(monkeypatch):
    def run(command, **kwargs):
        if '--query-gpu=index,uuid,utilization.gpu' in command:
            return subprocess.CompletedProcess(command, 0, '0, GPU-A, 50\n1, GPU-B, 90\n')
        return subprocess.CompletedProcess(command, 0, '100, GPU-A\n100, GPU-B\n200, GPU-B\n')
    monkeypatch.setattr(watch.subprocess, 'run', run)
    entries, error = watch.gpu_snapshot((0, 1), {100})
    assert error is None
    assert entries[0]['own_pids'] == [100] and entries[0]['shared'] is False
    assert entries[1]['own_pids'] == [100] and entries[1]['shared'] is True
    assert all(200 not in entry['own_pids'] for entry in entries)


def test_real_child_exit_is_not_reported_as_stall_or_success_claim(tmp_path):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(.8)'])
    try:
        log = tmp_path / 'train.log'
        log.touch()
        events = tmp_path / 'events.jsonl'
        run = subprocess.run([sys.executable, str(PATH), '--pid', str(child.pid), '--train-log', str(log),
                              '--events', str(events), '--interval-seconds', '.05', '--timeout-seconds', '3'],
                             capture_output=True, text=True, timeout=5)
        assert run.returncode == 0, run.stderr
        rows = [json.loads(line) for line in events.read_text().splitlines()]
        assert rows[-1]['status'] == 'TARGET_EXITED'
        assert 'correctness' in rows[-1]['interpretation']
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)


def test_watcher_internal_error_is_distinct_from_stall(tmp_path):
    log = tmp_path / 'train.log'
    log.touch()
    events = tmp_path / 'events-is-a-directory'
    events.mkdir()
    run = subprocess.run([sys.executable, str(PATH), '--pid', str(__import__('os').getpid()), '--train-log', str(log),
                          '--events', str(events)], capture_output=True, text=True, timeout=5)
    assert run.returncode == 2 and 'progress watchdog failed' in run.stderr


def test_mmap_fault_block_io_progress_with_unchanged_rchar():
    obj = tracker()
    base = {(100, 55): {'rchar': 8, 'wchar': 4, 'read_bytes': 1_000, 'write_bytes': 0}}
    update(obj, 0, processes=base)
    first = {(100, 55): {'rchar': 8, 'wchar': 4, 'read_bytes': 1_020, 'write_bytes': 0}}
    row = update(obj, 10, processes=first)
    assert row['io_delta']['rchar'] == 0 and row['io_delta']['read_bytes'] == 20
    assert not row['evidence']
    second = {(100, 55): {'rchar': 8, 'wchar': 4, 'read_bytes': 1_032, 'write_bytes': 0}}
    row = update(obj, 19, processes=second)
    assert row['evidence'] == [{'kind': 'tree_io', 'bytes': 32, 'syscall_bytes': 0, 'block_bytes': 32}]
    assert update(obj, 38, processes=second)['status'] == 'OBSERVING'
    assert update(obj, 39, processes=second)['status'] == 'NO_VISIBLE_PROGRESS'


def test_io_families_are_not_double_counted_and_reset_is_incomplete():
    obj = tracker()
    update(obj, 0)
    sample = {(100, 55): {'rchar': 20, 'wchar': 0, 'read_bytes': 20, 'write_bytes': 0}}
    assert update(obj, 10, processes=sample)['evidence'] == []
    reset = {(100, 55): {'rchar': 1, 'wchar': 0, 'read_bytes': 1, 'write_bytes': 0}}
    row = update(obj, 20, processes=reset)
    assert row['status'] == 'OBSERVATION_UNAVAILABLE'
    assert 'process_io_counter_decreased' in row['observation_gaps']
    assert row['io_delta']['rchar'] == row['io_delta']['read_bytes'] == 0


def test_real_mmap_page_fault_read_bytes_when_kernel_accounts_disk(tmp_path):
    import os
    if not hasattr(os, 'posix_fadvise') or not hasattr(os, 'POSIX_FADV_DONTNEED'):
        pytest.skip('fadvise unavailable')
    path = tmp_path / 'own-mmap-fixture'
    with path.open('wb') as f:
        f.write(b'a' * (2 * 1024 * 1024))
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    script = '''import mmap,os,sys,time
f=open(sys.argv[1],"rb",buffering=0)
m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
print("READY",flush=True)
time.sleep(.4)
s=sum(m[i] for i in range(0,len(m),4096))
print("DONE",flush=True)
time.sleep(2)
'''
    child = subprocess.Popen([sys.executable, '-c', script, str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'READY'
        _, before, errors = watch.process_tree(child.pid)
        assert not errors and len(before) == 1
        assert child.stdout.readline().strip() == 'DONE'
        _, after, errors = watch.process_tree(child.pid)
        assert not errors and set(after) == set(before)
        identity = next(iter(before))
        old, new = before[identity], after[identity]
        if new['read_bytes'] == old['read_bytes']:
            pytest.skip('kernel kept the test file in cache or did not charge block reads')
        assert new['rchar'] == old['rchar']
        obj = watch.ProgressTracker(start=0, timeout=10, startup=1, io_threshold=1, gpu_threshold=10)
        update(obj, 0, root=identity, processes=before)
        event = update(obj, 1, root=identity, processes=after)
        assert event['io_delta']['rchar'] == 0 and event['io_delta']['read_bytes'] > 0
        assert any(item['kind'] == 'tree_io' for item in event['evidence'])
    finally:
        child.terminate()
        child.wait(timeout=5)


def test_peer_progress_is_indirect_no_heartbeat_or_echo():
    a, b = tracker(), tracker()
    assert update(a, 0, peer_sequence=0)['local_activity_sequence'] == 0
    assert update(b, 0, peer_sequence=0)['local_activity_sequence'] == 0
    # Small writes accumulate over polls before they qualify.
    update(b, 5, processes={(100, 55): {'rchar': 0, 'wchar': 0, 'read_bytes': 20}}, peer_sequence=0)
    own = update(b, 10, processes={(100, 55): {'rchar': 0, 'wchar': 0, 'read_bytes': 32}}, peer_sequence=0)
    assert own['local_activity_sequence'] == 1
    remote = update(a, 11, peer_sequence=own['local_activity_sequence'])
    assert remote['evidence'] == [{'kind': 'peer_authenticated_activity', 'sequence': 1}]
    assert remote['local_activity_sequence'] == 0
    # Repeated heartbeats do not refresh; peer-observed activity cannot echo.
    assert update(a, 30, peer_sequence=1)['status'] == 'OBSERVING'
    assert update(a, 31, peer_sequence=1)['status'] == 'NO_VISIBLE_PROGRESS'
    unchanged = {(100, 55): {'rchar': 0, 'wchar': 0, 'read_bytes': 32}}
    assert update(b, 30, processes=unchanged, peer_sequence=0)['status'] == 'NO_VISIBLE_PROGRESS'


def test_peer_sequence_reset_or_malformed_does_not_refresh():
    obj = tracker()
    update(obj, 0, peer_sequence=0)
    update(obj, 5, peer_sequence=2)
    reset = update(obj, 10, peer_sequence=1)
    assert not reset['evidence'] and 'peer_activity_sequence_decreased' in reset['observation_gaps']
    assert update(obj, 25, peer_sequence=1)['status'] == 'OBSERVATION_UNAVAILABLE'
    obj = tracker()
    update(obj, 0, peer_sequence=0)
    assert update(obj, 20, peer_sequence=True)['status'] == 'OBSERVATION_UNAVAILABLE'
