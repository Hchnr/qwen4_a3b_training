"""Opt-in shell-leader tracer and subreaper; retain cooperative locks through ECHILD."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import time

from outer_signal_observer import capture
from preheld_gpu_locks import acquire, verify

WATCHED = {signal.SIGTERM, signal.SIGINT, signal.SIGHUP}


def proc(pid):
    try:
        x = Path(f'/proc/{pid}/stat').read_text(); f = x[x.rfind(')') + 2:].split()
        return {'state': f[0], 'ppid': int(f[1]), 'start': int(f[19])}
    except FileNotFoundError:
        return None


def direct_fd(pid):
    a = proc(pid)
    if not a or a['ppid'] != os.getpid(): return None
    try: fd = os.pidfd_open(pid)
    except ProcessLookupError: return None
    b = proc(pid)
    if not b or b['ppid'] != os.getpid() or a['start'] != b['start']:
        os.close(fd); return None
    return fd, a['start']


def supervise(*, base, node, proxy, proxy_sha256, command, lock_root, devices, expected_parent):
    if expected_parent <= 1 or os.getppid() != expected_parent:
        raise RuntimeError('launcher supervisor parent mismatch')
    if len(list(Path('/proc/self/task').iterdir())) != 1:
        raise RuntimeError('launcher supervisor must be single threaded')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0: raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER')
    signal.pthread_sigmask(signal.SIG_BLOCK, WATCHED)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0: raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG')
    if os.getppid() != expected_parent: raise RuntimeError('launcher supervisor parent disappeared')
    base = Path(base); lock_root = Path(lock_root); proxy = Path(proxy)
    event_path = base / f'launcher-signal-events-node{node}.jsonl'
    own_event_path = base / f'launcher-supervisor-signals-node{node}.jsonl'
    result_path = base / f'launcher-supervisor-result-node{node}.json'
    ready_path = base / f'launcher-trace-ready-node{node}.json'
    monitor_path = base / 'run' / f'diagnostic-node{node}' / 'memory-identity.json'
    node_dir = monitor_path.parent
    event_fd = own_fd = None; held = []; child = None; target_fd = None; target = None
    seen = []; errors = []; rescued = []; target_start = None; rc = 1; ready = False
    peer_enabled = os.environ.get("QWEN_FLASH_SSH_PEER_OBSERVE", "0") == "1"
    sampler = None; deferred_events = []
    try:
        event_fd = os.open(event_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        own_fd = os.open(own_event_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    except BaseException:
        if event_fd is not None: os.close(event_fd)
        raise

    def record(event):
        data = (json.dumps(event, sort_keys=True, separators=(',', ':')) + '\n').encode()
        sent = 0
        while sent < len(data):
            count = os.write(own_fd, data[sent:])
            if count <= 0: raise OSError('zero event write')
            sent += count
        os.fsync(own_fd)

    def on_signal(info):
        seen.append(info.si_signo); wall = time.time_ns(); mono = time.monotonic_ns(); forwarded = False
        if target_fd is not None:
            try: signal.pidfd_send_signal(target_fd, info.si_signo); forwarded = True
            except ProcessLookupError: pass
            except OSError as exc:
                errors.append('target_signal:' + type(exc).__name__)
                if child is not None and child.poll() is None:
                    try: child.terminate()
                    except ProcessLookupError: pass
        elif child is not None and child.poll() is None:
            # Before authenticated handshake the shell has not been released.
            try: child.terminate(); forwarded = True
            except ProcessLookupError: pass
        if peer_enabled and sampler is not None:
            raw = {'type':'signal', 'signal':info.si_signo, 'si_code':info.si_code,
                   'sender_pid':info.si_pid, 'sender_uid':info.si_uid,
                   'wall_ns':wall, 'mono_ns':mono, 'forwarded':forwarded,
                   'coverage_complete':False, 'capture_status':'async_or_unavailable'}
            if len(deferred_events) < 64: deferred_events.append(raw)
            elif 'signal_events_truncated' not in errors: errors.append('signal_events_truncated')
            if info.si_signo == signal.SIGTERM: sampler.submit('supervisor',raw)
            return
        try: event = capture(info)
        except Exception as exc:
            event = {'type': 'signal', 'signal': info.si_signo, 'si_code': info.si_code,
                     'sender_pid': info.si_pid, 'sender_uid': info.si_uid,
                     'capture_status': type(exc).__name__, 'coverage_complete': False}
        event.update(wall_ns=wall, mono_ns=mono, forwarded=forwarded)
        try: record(event)
        except OSError as exc:
            errors.append('event_write:' + type(exc).__name__)
            if child is not None and child.poll() is None:
                try: child.terminate()
                except ProcessLookupError: pass

    def receive(timeout):
        if sampler is not None: sampler.poll()
        try: info = signal.sigtimedwait(WATCHED, timeout)
        except InterruptedError: return False
        except OSError as exc:
            message = 'signal_wait:' + type(exc).__name__
            if message not in errors: errors.append(message)
            if child is not None and child.poll() is None:
                try: child.terminate()
                except ProcessLookupError: pass
            if timeout: time.sleep(min(.05, timeout))
            return False
        if info is None: return False
        on_signal(info); return True

    try:
        if not re.fullmatch(r'[0-9a-f]{64}', proxy_sha256): raise ValueError('invalid pinned proxy digest')
        st = proxy.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o022 or not os.access(proxy, os.X_OK):
            raise ValueError('unsafe tracer binary')
        if hashlib.sha256(proxy.read_bytes()).hexdigest() != proxy_sha256: raise ValueError('tracer digest mismatch')
        held = acquire(lock_root, devices)
        for fd in held: os.set_inheritable(fd, True)
        verify(lock_root, devices, held)
        if peer_enabled:
            from ssh_peer_async import PeerSampler
            sampler = PeerSampler(base, node, own_fd, trace_path=event_path)
        receive(0)
        if not seen:
            parent, child_socket = socket.socketpair(); parent.setblocking(False)
            env = dict(os.environ, QWEN_FLASH_SIGNAL_GUARD_PID=str(os.getpid()),
                       QWEN_FLASH_SUPERVISOR_LOCK_FDS=','.join(map(str, held)))
            try:
                child = subprocess.Popen([str(proxy), str(child_socket.fileno()), str(event_fd), '--', *command],
                                         env=env, pass_fds=tuple(held) + (child_socket.fileno(), event_fd),
                                         start_new_session=True,
                                         stdout=(base/f'launcher-proxy-node{node}.stdout').open('xb'),
                                         stderr=(base/f'launcher-proxy-node{node}.stderr').open('xb'))
            finally:
                child_socket.close(); os.close(event_fd); event_fd = None
            deadline = time.monotonic() + 30; hello = b''
            while b'\n' not in hello and len(hello) < 64 and time.monotonic() < deadline:
                receive(0)
                if seen or child.poll() is not None: break
                readable, _, _ = select.select([parent], [], [], .05)
                if readable:
                    part = parent.recv(64-len(hello))
                    if not part: break
                    hello += part
            if not seen:
                if not re.fullmatch(rb'PID [1-9][0-9]*\n', hello): raise RuntimeError('tracer handshake incomplete')
                target = int(hello[4:-1]); a = proc(target); proxy_info = proc(child.pid)
                if not a or a['ppid'] != child.pid or a['state'] not in ('T', 't') or not proxy_info or proxy_info['ppid'] != os.getpid():
                    raise RuntimeError('traced shell parent/state mismatch')
                target_fd = os.pidfd_open(target); b = proc(target); proxy_again = proc(child.pid)
                if not b or b['ppid'] != child.pid or b['start'] != a['start'] or not proxy_again or proxy_again['start'] != proxy_info['start']:
                    raise RuntimeError('traced shell identity changed')
                target_start = a['start']
                ready_path.write_text(json.dumps({'supervisor_pid': os.getpid(), 'proxy_pid': child.pid,
                    'shell_pid': target, 'shell_start': target_start, 'lock_count': len(held),
                    'scope': 'shell leader only; descendants are not traced', 'coverage_complete': False}) + '\n')
                parent.sendall(b'GO\n'); ready = True
            parent.close()
            if seen and child.poll() is None:
                child.terminate()
            while child.poll() is None: receive(.05)
            rc = child.returncode
    except Exception as exc:
        errors.append('launch:' + type(exc).__name__)
        if child is not None and child.poll() is None:
            try: child.terminate()
            except ProcessLookupError: pass
        if child is not None:
            while child.poll() is None: receive(.05)
            rc = child.returncode

    # Preserve a known local memory observer while adopted job descendants drain.
    # If node startup began but observer identity is missing, retain the locks
    # and wait rather than guessing which child is safe to terminate.
    if sampler is not None: sampler.poll(); sampler.close_idle()
    monitor = None; deadlines = {}; timed_out = False; start = time.monotonic(); empty = False
    while True:
        receive(0)
        try:
            while True:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if not pid: break
                if sampler is not None: sampler.note_reaped(pid, status)
        except ChildProcessError:
            empty = True; break
        if monitor is None and monitor_path.is_file():
            try:
                m = json.loads(monitor_path.read_text()); monitor = (int(m['pid']), int(m['start']))
            except (OSError, ValueError, KeyError, TypeError):
                if 'invalid_monitor_identity' not in errors: errors.append('invalid_monitor_identity')
        try: kids = [int(x) for x in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]
        except OSError:
            if 'children_unreadable' not in errors: errors.append('children_unreadable')
            kids = []
        allow_rescue = monitor is not None or not node_dir.exists()
        others = []
        for pid in kids:
            x = proc(pid)
            if monitor is not None and x and pid == monitor[0] and x['start'] == monitor[1]: continue
            others.append(pid)
        for pid in (others if allow_rescue else []):
            if sampler is not None and sampler.owns(pid): continue
            try:
                identity = direct_fd(pid)
                if identity is None: continue
                fd, st = identity
                try:
                    now = time.monotonic(); first = deadlines.setdefault((pid, st), now)
                    sig = signal.SIGTERM if now-first < 5 else signal.SIGKILL
                    signal.pidfd_send_signal(fd, sig)
                    if not any(x['pid'] == pid and x['start'] == st for x in rescued):
                        rescued.append({'pid': pid, 'start': st, 'first_signal': int(sig)})
                finally: os.close(fd)
            except ProcessLookupError: pass
            except OSError as exc:
                message = 'rescue:' + type(exc).__name__
                if message not in errors: errors.append(message)
        if monitor is not None and not others:
            try:
                identity = direct_fd(monitor[0])
                if identity is not None:
                    fd, st = identity
                    try:
                        if st == monitor[1]: signal.pidfd_send_signal(fd, signal.SIGTERM)
                    finally: os.close(fd)
            except ProcessLookupError: pass
            except OSError as exc:
                message = 'monitor_stop:' + type(exc).__name__
                if message not in errors: errors.append(message)
        if time.monotonic() - start > 30: timed_out = True
        receive(.05)
    while receive(0): pass
    if sampler is not None:
        # Only now may logging block: the entire process tree has reached ECHILD.
        # Avoid duplicating the primary event if the worker already wrote it.
        try:
            logged = set()
            for line in own_event_path.read_text().splitlines():
                item = json.loads(line); logged.add(item.get('mono_ns'))
            for event in deferred_events:
                if event['mono_ns'] not in logged: record(event)
            sampler.finalize_after_echild()
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append('peer_finalize:' + type(exc).__name__)
    result = {'status': 'CLEAN_EXIT_ECHILD' if rc == 0 and ready and empty and not seen and not errors and not rescued and not timed_out else 'INCOMPLETE',
              'proxy_exit': rc, 'tree_empty_echild': empty, 'shell_pid': target, 'shell_start': target_start,
              'signals_seen': seen, 'rescued': rescued, 'timed_out': timed_out, 'errors': errors,
              'shell_trace_coverage_complete': False, 'acquired_lock_count': len(held),
              'locks_retained_until_echild': bool(held) and empty}
    from world16_inner_release_gate import assess_inner_echild
    result['inner_supervisor_echild'] = assess_inner_echild(base, node)
    result_path.write_text(json.dumps(result, sort_keys=True) + '\n')
    if target_fd is not None: os.close(target_fd)
    if event_fd is not None: os.close(event_fd)
    os.close(own_fd)
    for fd in held: os.close(fd)
    for sig in WATCHED: signal.signal(sig, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, WATCHED)
    return 0 if result['status'] == 'CLEAN_EXIT_ECHILD' else 1


def main():
    if len(sys.argv) != 4: raise SystemExit('usage: launcher_signal_supervisor.py BASE NODE PROXY_SHA256')
    base = Path(sys.argv[1]); node = int(sys.argv[2]); digest = sys.argv[3]
    if node not in (0, 1) or not base.is_absolute() or not base.is_relative_to('/tmp') or base.resolve(strict=True) != base:
        raise ValueError('invalid canonical node-local launcher base')
    expected_parent = int(os.environ.pop('QWEN_FLASH_SUPERVISOR_PARENT_PID', '0'))
    return supervise(base=base, node=node, proxy=base/'run'/'signal_trace_proxy', proxy_sha256=digest,
                     command=['bash', str(base/'locked-admit-launch.sh'), str(node)],
                     lock_root=Path('/tmp'), devices=range(8), expected_parent=expected_parent)


if __name__ == '__main__':
    raise SystemExit(main())
