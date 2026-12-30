"""Bounded, Linux-only subreaper for local synthetic distributed tests."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import time


def _children():
    """Read only children of this dedicated launcher/subreaper."""
    return [int(value) for value in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]


def _signal_adopted(pid, signum=signal.SIGKILL):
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
            signal.pidfd_send_signal(fd, signum)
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
