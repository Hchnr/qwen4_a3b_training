"""Node-local, bounded launcher for the CPU-only WORLD16 weighted data audit.

Run once on each idle allocated node, with node-rank 0 and 1 and identical
snapshot, python, master address and port. The audit may access loader caches.
The output is node-local and must be collected separately from both nodes.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


_DISTRIBUTED_PREFIXES = ('PET_', 'TORCHELASTIC_', 'RANK', 'WORLD', 'LOCAL', 'GROUP',
                         'MASTER', 'ROLE', 'NODE_RANK')


def clean_env(environ, snapshot):
    env = {key: value for key, value in environ.items()
           if not key.startswith(_DISTRIBUTED_PREFIXES)}
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(snapshot / 'src'),
                'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
    return env


def _run_same_session_probe(command, environ, output, timeout_seconds):
    # TEST HELPER ONLY. A process can create a new session and escape killpg.
    # Never use this to supervise torchrun or declare a process tree clean.
    with output.open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, env=environ, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        received = []
        def interrupt(signum, _frame):
            received.append(signum)
            raise InterruptedError('launcher interrupted')
        old_handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            return process.wait(timeout=timeout_seconds)
        except (subprocess.TimeoutExpired, InterruptedError):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            return 128 + received[0] if received else 124
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def _children():
    """Read only children of this dedicated launcher/subreaper."""
    return [int(value) for value in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]


def _signal_adopted(pid):
    """Pin a direct child to a pidfd and recheck parent before signalling."""
    def parent_and_start():
        try:
            text = Path(f'/proc/{pid}/stat').read_text()
            fields = text[text.rfind(')') + 2:].split()
            return int(fields[1]), int(fields[19])
        except FileNotFoundError:
            return None
    first = parent_and_start()
    if first is None or first[0] != os.getpid():
        return False
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        if parent_and_start() != first:
            return False
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True
    finally:
        os.close(fd)


def _run_subreaped(command, environ, output, timeout_seconds, *, grace_seconds=5, drain_seconds=60, healthcheck=None):
    """Run in a dedicated process, cleaning even children that call setsid().

    Returns (exit code, cleanup report). ECHILD, rather than a process-group
    probe, is required before cleanup can be marked successful. The launcher
    must not own unrelated children.
    """
    if _children():
        raise RuntimeError('subreaper must start with no existing children')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'cannot enable child subreaper')
    received = []
    def interrupt(signum, _frame):
        received.append(signum)
    watched = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old = {sig: signal.signal(sig, interrupt) for sig in watched}
    process = None
    try:
        with output.open('x', encoding='utf-8') as log:
            process = subprocess.Popen(command, env=environ, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            deadline = time.monotonic() + timeout_seconds
            terminated_at = None
            timed_out = False
            health_abort = False
            while process.poll() is None:
                now = time.monotonic()
                health_failed = False
                if healthcheck is not None:
                    try:healthcheck()
                    except Exception:health_failed = True
                if terminated_at is None and (received or now >= deadline or health_failed):
                    timed_out = not received and not health_failed
                    health_abort = health_failed
                    terminated_at = now
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                if terminated_at is not None and now - terminated_at >= grace_seconds:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                time.sleep(.05)
            code = process.wait()
        if received:
            code = 128 + received[0]
        elif health_abort:
            code = 1
        elif timed_out:
            code = 124
        elif code < 0:
            code = 128 - code
        # Children orphaned by torchrun can have their own sessions. As a
        # subreaper we adopt them; killing each direct child recursively exposes
        # further descendants. Never signal anything other than our children.
        signalled, reaped = set(), []
        started_draining = time.monotonic()
        deadline = started_draining + drain_seconds
        echild = False
        while time.monotonic() < deadline:
            # Reap exited children before signalling: pidfd_send_signal can
            # report success for an already-dead zombie. The wait status, not
            # successful signal delivery, determines whether cleanup killed it.
            while True:
                try:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    echild = True
                    break
                if pid == 0:
                    break
                clean = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
                killed = pid in signalled and os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
                reaped.append({'pid': pid, 'clean_exit': clean, 'killed_after_signal': killed})
                signalled.discard(pid)
            if echild:
                break
            if time.monotonic() - started_draining >= grace_seconds:
                for pid in _children():
                    if pid not in signalled and _signal_adopted(pid):
                        signalled.add(pid)
            time.sleep(.05)
        report = {'tree_empty_echild': echild, 'adopted_children_signalled': sum(x['killed_after_signal'] for x in reaped),
                  'adopted_children_reaped': len(reaped), 'adopted_abnormal_exits': sum(not x['clean_exit'] for x in reaped),
                  'timed_out': timed_out, 'interrupted': bool(received), 'health_abort': health_abort}
        if received:
            code = 128 + received[0]
        elif not echild or (code == 0 and report['adopted_abnormal_exits']):
            code = 1
        return code, report
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--python', required=True, type=Path)
    parser.add_argument('--node-rank', required=True, type=int, choices=(0, 1))
    parser.add_argument('--master-addr', required=True)
    parser.add_argument('--master-port', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path, help='new file under this node /tmp')
    parser.add_argument('--timeout-seconds', type=int, default=1800)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    snapshot = args.snapshot.resolve(strict=True)
    # Do not resolve the executable symlink: CPython locates pyvenv.cfg from
    # the invoked path, so resolving /opt/venv/bin/python can bypass the venv.
    python = args.python.absolute()
    if not python.is_file():
        raise ValueError('python executable does not exist')
    output = args.output.resolve()
    if not output.is_relative_to(Path('/tmp')) or output == Path('/tmp'):
        raise ValueError('output must be a new file under node-local /tmp')
    if not 1024 <= args.master_port <= 65535 or not args.master_addr:
        raise ValueError('invalid rendezvous address/port')
    if not 60 <= args.timeout_seconds <= 3600:
        raise ValueError('invalid outer timeout')
    script = snapshot / 'tools/flash_next_weighted_data_audit.py'
    config = snapshot / 'configs/run/flash_next_16gpu_2k_weighted_frozen_engram_ga4.toml'
    if not script.is_file() or not config.is_file() or not (snapshot / 'src/qwen_sft').is_dir():
        raise ValueError('incomplete fixed snapshot')
    command = [str(python), '-m', 'torch.distributed.run', '--nnodes=2', '--nproc-per-node=8',
               '--max-restarts=0', f'--node-rank={args.node_rank}', f'--master-addr={args.master_addr}',
               f'--master-port={args.master_port}', str(script), '--config', str(config),
               '--timeout-seconds', str(max(30, min(1200, args.timeout_seconds - 30)))]
    env = clean_env(os.environ, snapshot)
    if args.dry_run:
        print(json.dumps({'status': 'DRY_RUN', 'argv': command, 'output': str(output),
                          'inherited_distributed_variables':
                              [k for k in env if k.startswith(_DISTRIBUTED_PREFIXES)],
                          'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES']}, sort_keys=True))
        return 0
    code, cleanup = _run_subreaped(command, env, output, args.timeout_seconds)
    print(json.dumps({'status': 'COMPLETED' if code == 0 else 'INCOMPLETE',
                      'exit_code': code, 'cleanup': cleanup, 'output': str(output)}, sort_keys=True))
    return code


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps({'status': 'INCOMPLETE', 'error_type': type(exc).__name__}))
        sys.exit(1)
