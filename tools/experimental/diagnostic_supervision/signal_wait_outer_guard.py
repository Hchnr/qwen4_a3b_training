"""Opt-in subreaper: capture direct TERM provenance and retain locks through ECHILD."""
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from outer_signal_observer import capture

parent_pid = int(os.environ.pop('QWEN_FLASH_EXPECTED_LAUNCHER_PID', '0'))
if parent_pid <= 1 or os.getppid() != parent_pid:
    raise SystemExit('missing or mismatched launcher parent')
if len(list(Path('/proc/self/task').iterdir())) != 1:
    raise SystemExit('signal observer requires a single-threaded outer process')
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(36, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER')
out = Path(sys.argv[1]); config = sys.argv[2]; base = Path(__file__).resolve().parent
watched = {signal.SIGTERM, signal.SIGINT, signal.SIGHUP}
signal.pthread_sigmask(signal.SIG_BLOCK, watched)
child = None; child_fd = None; seen = []; errors = []; rescued = []
# Exclusive, node-local log; failure before spawn leaves no child tree.
event_fd = os.open(out / 'outer-signal-events.jsonl', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)


def handle(info):
    seen.append(info.si_signo)
    received_wall = time.time_ns(); received_mono = time.monotonic_ns()
    forwarded = False
    # Stop the verified child before touching /proc or the event log. A slow
    # metadata read or fsync must not delay delivery of a user stop signal.
    if child is not None and child.poll() is None:
        try:
            if child_fd is None:
                child.send_signal(info.si_signo)  # unreaped direct child still owns its PID
            else:
                signal.pidfd_send_signal(child_fd, info.si_signo)
            forwarded = True
        except ProcessLookupError:
            pass
        except OSError as exc:
            errors.append('forward:' + type(exc).__name__)
            try: child.send_signal(info.si_signo)
            except ProcessLookupError: pass
            except OSError as fallback: errors.append('forward_fallback:' + type(fallback).__name__)
    try:
        event = capture(info)
    except Exception as exc:
        event = {'type': 'signal', 'signal': info.si_signo, 'si_code': info.si_code,
                 'sender_pid': info.si_pid, 'sender_uid': info.si_uid,
                 'capture_status': type(exc).__name__, 'coverage_complete': False}
    event.update(forwarded=forwarded, wall_ns=received_wall, mono_ns=received_mono)
    try:
        data = (json.dumps(event, sort_keys=True, separators=(',', ':')) + '\n').encode()
        written = 0
        while written < len(data):
            count = os.write(event_fd, data[written:])
            if count <= 0: raise OSError('zero event write')
            written += count
        os.fsync(event_fd)
    except OSError as exc:
        errors.append('event_write:' + type(exc).__name__)
        if child is not None and child.poll() is None:
            try: child.terminate()
            except ProcessLookupError: pass


def receive(timeout):
    try:
        info = signal.sigtimedwait(watched, timeout)
    except InterruptedError:
        return False
    except OSError as exc:
        message = 'signal_wait:' + type(exc).__name__
        if message not in errors: errors.append(message)
        if child is not None and child.poll() is None:
            try: child.terminate()
            except ProcessLookupError: pass
            except OSError as fallback:
                message = 'terminate_fallback:' + type(fallback).__name__
                if message not in errors: errors.append(message)
        if timeout: time.sleep(min(timeout, .05))
        return False
    if info is None: return False
    handle(info)
    return True


if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG')
if os.getppid() != parent_pid:
    raise SystemExit('launcher parent disappeared')
rc = 1
try:
    receive(0)
    if not seen:
        env = dict(os.environ, QWEN_FLASH_OUTER_PID=str(os.getpid()))
        child = subprocess.Popen([sys.executable, str(base/'exec_guard.py'), str(base/'runtime_guard.py'), str(out), config], env=env)
        try:
            child_fd = os.pidfd_open(child.pid)
        except OSError as exc:
            errors.append('pidfd_open:' + type(exc).__name__)
            if child.poll() is None: child.terminate()
        while True:
            receive(.05)
            result = child.poll()
            if result is not None:
                rc = result
                break
except Exception as exc:
    errors.append('launch_or_wait:' + type(exc).__name__)
    if child is not None and child.poll() is None:
        try: child.terminate()
        except ProcessLookupError: pass
    if child is not None:
        while child.poll() is None:
            receive(.05)
        rc = child.returncode

# Only direct adopted children are signalled. Keep locks while waiting for ECHILD,
# including when a child is in D state. Consume signals during the entire drain.
deadlines = {}; timed_out = False; start = time.monotonic()
while True:
    receive(0)
    try:
        while True:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if not pid: break
    except ChildProcessError:
        break
    try:
        children = [int(p) for p in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]
        for pid in children:
            try:
                fd = os.pidfd_open(pid)
                try:
                    st = Path(f'/proc/{pid}/stat').read_text(); fields = st[st.rfind(')')+2:].split()
                    if int(fields[1]) != os.getpid(): continue
                    now = time.monotonic(); first = deadlines.setdefault((pid, int(fields[19])), now)
                    sig = signal.SIGTERM if now-first < 5 else signal.SIGKILL
                    signal.pidfd_send_signal(fd, sig)
                    if pid not in [x['pid'] for x in rescued]:
                        rescued.append({'pid': pid, 'start': int(fields[19]), 'first_signal': int(sig)})
                finally:
                    os.close(fd)
            except (ProcessLookupError, FileNotFoundError):
                pass
    except OSError as exc:
        message = 'drain:' + type(exc).__name__
        if message not in errors: errors.append(message)
    if time.monotonic() - start > 30: timed_out = True
    receive(.05)

# Drain signals already pending before publishing a clean result. Signals that
# race with final publication retain default termination semantics on unblock;
# callers must also check this process' actual exit status.
while receive(0):
    pass
result = {'tree_empty_echild': True, 'guard_exit': rc, 'signals_seen': seen,
          'rescued': rescued, 'timed_out': timed_out, 'errors': errors,
          'outer_signal_coverage_complete': False}
(out/'outer-signal-result.json').write_text(json.dumps(result, sort_keys=True)+'\n')
if child_fd is not None: os.close(child_fd)
os.close(event_fd)
for sig in watched: signal.signal(sig, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, watched)
raise SystemExit(0 if rc == 0 and not seen and not rescued and not timed_out and not errors else 1)
