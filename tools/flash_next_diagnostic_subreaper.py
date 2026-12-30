"""Fail-closed, node-local process-tree supervision for a diagnostic launcher."""

import ctypes
import os
from pathlib import Path
import signal
import subprocess
import time


def _children():
    return [int(x) for x in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]


def _identity(pid):
    try:
        value = Path(f'/proc/{pid}/stat').read_text()
        fields = value[value.rfind(')') + 2:].split()
        return int(fields[1]), int(fields[19]), fields[0]
    except FileNotFoundError:
        return None


def _signal_live_child(pid):
    first = _identity(pid)
    if first is None or first[0] != os.getpid() or first[2] in ('Z', 'X', 'x'):
        return False
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        current = _identity(pid)
        if (current is None or current[:2] != first[:2] or
                current[0] != os.getpid() or current[2] in ('Z', 'X', 'x')):
            return False
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True
    finally:
        os.close(fd)


def _run_subreaped(command, environ, output, timeout_seconds, *, grace_seconds=5,
                    drain_seconds=60, natural_drain_seconds=5):
    if _children():
        raise RuntimeError('dedicated subreaper must start without existing children')
    if min(timeout_seconds, drain_seconds) <= 0 or not 0 <= natural_drain_seconds <= drain_seconds:
        raise ValueError('invalid timeout or drain interval')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'cannot enable child subreaper')
    received = []
    def interrupt(signum, _frame):
        received.append(signum)
    watched = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old = {sig: signal.signal(sig, interrupt) for sig in watched}
    try:
        with output.open('x', encoding='utf-8') as log:
            process = subprocess.Popen(command, env=environ, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            deadline = time.monotonic() + timeout_seconds
            terminated_at = None
            timed_out = False
            while process.poll() is None:
                now = time.monotonic()
                if terminated_at is None and (received or now >= deadline):
                    timed_out = not received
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
        elif timed_out:
            code = 124
        elif code < 0:
            code = 128 - code
        started = time.monotonic()
        deadline = started + drain_seconds
        reaped_zero = reaped_nonzero = reaped_signalled = sent = 0
        echild = False
        while time.monotonic() < deadline:
            # Reap all already-exited children before considering any signal.
            while True:
                try:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    echild = True
                    break
                if pid == 0:
                    break
                if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
                    reaped_zero += 1
                elif os.WIFEXITED(status):
                    reaped_nonzero += 1
                else:
                    reaped_signalled += 1
            if echild:
                break
            if time.monotonic() - started >= natural_drain_seconds:
                for pid in _children():
                    if _signal_live_child(pid):
                        sent += 1
            time.sleep(.05)
        report = {'cleanup_schema': 2, 'tree_empty_echild': echild, 'adopted_children_signalled': sent,
                  'adopted_reaped_exit_zero': reaped_zero, 'adopted_reaped_exit_nonzero': reaped_nonzero,
                  'adopted_reaped_signalled': reaped_signalled, 'timed_out': timed_out,
                  'interrupted': bool(received)}
        if received:
            code = 128 + received[0]
        elif not echild or (code == 0 and (sent or reaped_nonzero or reaped_signalled)):
            code = 1
        return code, report
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
