#!/usr/bin/env python3
"""Opt-in two-rank real torchrun Gloo/NCCL diagnostic; no model and no MFU."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUPERVISION = ROOT / 'tools/experimental/diagnostic_supervision'
WORKLOAD = Path(__file__).resolve().parent
EXPECTED_PYTHON = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'


def require_idle_devices(devices):
    if len(devices) != 2 or len(set(devices)) != 2 or any(x not in range(8) for x in devices):
        raise ValueError('exactly two different device indices 0..7 required')
    held = []
    try:
        # Cooperate with both known families of GPU jobs. Each lock is passed
        # to the outer subreaper, so it remains held until its child tree exits.
        for prefix in ('qwen-selective-gpu', 'qwen-expert-retain-gpu'):
            for i in sorted(devices):
                fd = os.open(f'/tmp/{prefix}{i}.lock', os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
                held.append(fd)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cmd = ['nvidia-smi', '--format=csv,noheader,nounits']
        rows = subprocess.check_output(cmd + ['--query-gpu=index,uuid,memory.used,utilization.gpu'], text=True, timeout=10)
        inventory = {}
        for row in rows.splitlines():
            index, uuid, memory, busy = [x.strip() for x in row.split(',')]
            inventory[int(index)] = (uuid, int(memory), int(busy))
        apps = subprocess.check_output(cmd + ['--query-compute-apps=gpu_uuid,pid'], text=True, timeout=10)
        selected = {inventory[i][0] for i in devices}
        if any(inventory[i][1] > 3 or inventory[i][2] != 0 for i in devices):
            raise RuntimeError('selected GPU memory/utilization not idle')
        if any(line.split(',')[0].strip() in selected for line in apps.splitlines() if line.strip()):
            raise RuntimeError('selected GPU has an existing compute process')
        return held
    except BaseException:
        for fd in held:
            os.close(fd)
        raise


def wait_path(path, proc, deadline):
    while time.monotonic() < deadline:
        if path.exists():
            return
        if proc.poll() is not None:
            raise RuntimeError(f'guard exited {proc.returncode} before {path.name}')
        time.sleep(.05)
    raise TimeoutError(f'timed out waiting for {path.name}')


def agent_parent_and_start(pid):
    text = Path(f'/proc/{pid}/stat').read_text()
    fields = text[text.rfind(')') + 2:].split()
    return int(fields[1]), int(fields[19])


def run_case(base, runner, binary_sha, backend, devices, locks, name, traced, inject_signal):
    out = base / name
    out.mkdir(mode=0o700)
    (out / 'supervisor.ready').touch(mode=0o600)
    cfg = {'local_world_size': 2, 'qsa_mode': '1', 'absolute_timeout_seconds': 120,
           'module': 'rank_workload', 'module_args': [],
           'torchrun_args': ['--standalone', '--nnodes=1', '--nproc-per-node=2'],
           **({'signal_tracer_sha256': binary_sha} if traced else {})}
    config = out / 'config.json'
    config.write_text(json.dumps(cfg))
    env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()), QWEN_FLASH_QSA_DENSE_IMPLICIT='1',
               QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1' if traced else '0',
               SIGNAL_CONTRACT_BACKEND=backend, SIGNAL_CONTRACT_OUT=str(out),
               SIGNAL_CONTRACT_HOLD='1' if inject_signal else '0',
               CUDA_VISIBLE_DEVICES=','.join(map(str, devices)) if backend == 'nccl' else '',
               PYTHONPATH=str(WORKLOAD), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    deadline = time.monotonic() + 120
    # The driver is single-threaded and has not imported torch. If it dies,
    # the guard receives TERM and retains inherited device locks until drained.
    parent_pid = os.getpid()
    def parent_death_guard():
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent_pid:
            os._exit(125)
    with (out / 'guard-stdout.log').open('x') as stdout, (out / 'guard-stderr.log').open('x') as stderr:
        outer_name = 'signal_wait_outer_guard.py' if traced else 'signal_outer_guard.py'
        proc = subprocess.Popen([sys.executable, str(runner / outer_name), str(out), str(config)],
                                env=env, stdout=stdout, stderr=stderr, pass_fds=tuple(locks),
                                preexec_fn=parent_death_guard)
        try:
            wait_path(out / 'ready.json', proc, deadline)
            ready = json.loads((out / 'ready.json').read_text())
            if traced:
                parent, start = agent_parent_and_start(ready['agent'])
                if parent != ready['tracer']:
                    raise RuntimeError('traced torchrun parent mismatch')
                status = Path(f"/proc/{ready['agent']}/status").read_text()
                tracer_pid = int(next(x.split()[1] for x in status.splitlines() if x.startswith('TracerPid:')))
                if tracer_pid != ready['tracer']:
                    raise RuntimeError('kernel TracerPid differs from reported tracer')
            for rank in range(2):
                wait_path(out / f'workload-rank-{rank}.json', proc, deadline)
            if inject_signal:
                if not traced:
                    raise RuntimeError('signal injection requires explicit tracer case')
                outer_parent, outer_start = agent_parent_and_start(proc.pid)
                if outer_parent != os.getpid():
                    raise RuntimeError('outer parent mismatch before signal')
                fd = os.pidfd_open(proc.pid)
                try:
                    if agent_parent_and_start(proc.pid) != (outer_parent, outer_start):
                        raise RuntimeError('outer identity changed before signal')
                    signal.pidfd_send_signal(fd, inject_signal)
                finally:
                    os.close(fd)
            else:
                (out / 'workload-release').touch(mode=0o600, exist_ok=False)
            rc = proc.wait(timeout=max(.1, deadline - time.monotonic()))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
    outer = json.loads((out / 'outer-signal-result.json').read_text())
    if not outer.get('tree_empty_echild') or outer.get('rescued') or outer.get('errors'):
        raise RuntimeError(f'outer guard did not cleanly reap: {outer}')
    result = json.loads((out / 'result.json').read_text())
    if not result.get('tree_empty_echild'):
        raise RuntimeError('guard did not reap all child processes')
    workloads = [json.loads((out / f'workload-rank-{r}.json').read_text()) for r in range(2)]
    if any(x != {'rank': r, 'world': 2, 'sum': 3, 'backend': backend, 'tracer_pid': 0}
           for r, x in enumerate(workloads)):
        raise RuntimeError('unexpected rank output or rank was traced')
    if inject_signal:
        if rc == 0 or result.get('status') != 'INCOMPLETE':
            raise RuntimeError('signal case did not fail closed')
    elif rc != 0 or result.get('status') != 'CLEAN_EXIT_ECHILD':
        raise RuntimeError(f'normal guard failed: {result}')
    if traced:
        events = [json.loads(x) for x in (out / 'signal-events.jsonl').read_text().splitlines()]
        if events[0].get('target_pid') != ready['agent']:
            raise RuntimeError('signal trace target mismatch')
        if inject_signal:
            outer_events = [json.loads(x) for x in (out / 'outer-signal-events.jsonl').read_text().splitlines()]
            received = [e for e in outer_events if e.get('type') == 'signal' and e.get('signal') == inject_signal]
            if (len(received) != 1 or not received[0].get('sender_known')
                    or received[0].get('sender_pid') != os.getpid() or not received[0].get('forwarded')):
                raise RuntimeError('outer signal capture or forwarding mismatch')
            if inject_signal == signal.SIGTERM:
                if (received[0].get('cmdline_sha256_status') != 'ok'
                        or received[0].get('cmdline_sha256') != hashlib.sha256(Path('/proc/self/cmdline').read_bytes()).hexdigest()):
                    raise RuntimeError('outer signal digest mismatch')
            elif received[0].get('capture_status') != 'not_requested':
                raise RuntimeError('unexpected non-TERM metadata capture')
        elif events[-1].get('type') != 'exit' or events[-1].get('exit_code') != 0:
            raise RuntimeError('normal trace exit missing')
    return {'status': result['status'], 'rank_output': workloads}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--backend', choices=('gloo', 'nccl'), required=True)
    ap.add_argument('--devices', default='', help='for NCCL only, e.g. 0,1')
    ap.add_argument('--out', type=Path, required=True, help='new node-local /tmp directory')
    args = ap.parse_args()
    if sys.executable != EXPECTED_PYTHON:
        raise ValueError('use the exact pinned shared venv interpreter')
    out = args.out
    if not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists() or out.parent.resolve(strict=True) != out.parent:
        raise ValueError('output must be a new canonical node-local /tmp directory')
    if args.backend == 'gloo':
        if args.devices:
            raise ValueError('Gloo case must not specify GPUs')
        devices, locks = [], []
    else:
        devices = [int(x) for x in args.devices.split(',')]
        locks = require_idle_devices(devices)
    previous_handlers = {}
    def request_stop(signum, _frame):
        raise InterruptedError(f'contract driver received signal {signum}')
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous_handlers[signum] = signal.signal(signum, request_stop)
    try:
        out.mkdir(mode=0o700)
        runner = out / 'runner'
        runner.mkdir(mode=0o700)
        for name in ('runtime_guard.py', 'rank_gate.py', 'exec_agent.py', 'rank_parent_death.py', 'exec_guard.py', 'signal_outer_guard.py', 'signal_wait_outer_guard.py', 'outer_signal_observer.py'):
            shutil.copyfile(SUPERVISION / name, runner / name)
        binary = runner / 'signal_trace_proxy'
        subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
                        str(SUPERVISION / 'signal_trace_proxy.c'), '-o', str(binary)], check=True, timeout=30)
        binary_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
        baseline = run_case(out, runner, binary_sha, args.backend, devices, locks, 'baseline', False, False)
        traced = run_case(out, runner, binary_sha, args.backend, devices, locks, 'traced', True, False)
        if baseline['rank_output'] != traced['rank_output']:
            raise RuntimeError('baseline/traced workload output differs')
        injected = run_case(out, runner, binary_sha, args.backend, devices, locks, 'injected_term', True, signal.SIGTERM)
        hup = (run_case(out, runner, binary_sha, args.backend, devices, locks, 'injected_hup', True, signal.SIGHUP)
               if args.backend == 'gloo' else None)
        summary = {'status': 'PASS', 'backend': args.backend, 'binary_sha256': binary_sha,
                   'baseline': baseline['status'], 'traced': traced['status'],
                   'injected_term': injected['status'], 'injected_hup': hup['status'] if hup else 'not_run', 'scope': 'two-rank tiny collective, not FSDP or MFU',
                   'signal_trace_scope': 'torchrun leader thread only; other threads can miss delivery',
                   'outer_signal_scope': 'single-thread outer; direct sender only, noncatchable signals not observed'}
        with (out / 'summary.json').open('x') as stream:
            json.dump(summary, stream, indent=2)
            stream.write('\n')
        print(json.dumps(summary))
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        for fd in locks:
            os.close(fd)


if __name__ == '__main__':
    main()
