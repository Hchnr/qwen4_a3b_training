"""Bounded, best-effort /proc metadata for a signal sender; no raw argv or environment output."""
import errno
import hashlib
import os
from pathlib import Path
import signal
import time

_USER_CODES = {0, -1, -6}  # Linux SI_USER, SI_QUEUE, SI_TKILL
_LIMIT = 8 * 1024 * 1024


def _error(exc):
    if isinstance(exc, OSError) and exc.errno in (errno.ENOENT, errno.ESRCH): return 'gone'
    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM): return 'permission'
    return 'unknown'


def _stat(root, pid):
    text = (root / str(pid) / 'stat').read_text()
    close = text.rfind(')')
    if close < 0: raise ValueError('invalid proc stat')
    fields = text[close + 2:].split()
    return {'state': fields[0], 'ppid': int(fields[1]), 'pgid': int(fields[2]), 'starttime_ticks': int(fields[19])}


def _identity(x):
    return x['ppid'], x['pgid'], x['starttime_ticks']


def _snapshot(root, pid):
    result = {'pid': pid, 'proc_status': 'unknown', 'identity_proven': False}
    if type(pid) is not int or pid <= 0:
        result['proc_status'] = 'not_visible'; return result
    try:
        first = _stat(root, pid)
        comm = (root / str(pid) / 'comm').read_bytes()[:64].rstrip(b'\n').decode('utf-8', 'backslashreplace')
        try:
            pid_ns = os.readlink(root / str(pid) / 'ns' / 'pid')
            ns_status = 'ok'
        except OSError as exc:
            pid_ns = ''; ns_status = _error(exc)
        second = _stat(root, pid)
        if _identity(first) != _identity(second):
            result['proc_status'] = 'changed'; return result
        result.update(second, proc_status='ok', comm=comm, pid_ns_status=ns_status, pid_ns=pid_ns)
    except (OSError, ValueError, IndexError) as exc:
        result['proc_status'] = _error(exc)
    return result


def _digest_cmdline(root, pid):
    try:
        fd = os.open(root / str(pid) / 'cmdline', os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError as exc:
        return _error(exc), ''
    try:
        sha = hashlib.sha256(); size = 0
        while True:
            data = os.read(fd, min(65536, _LIMIT + 1 - size))
            if not data:
                return ('ok', sha.hexdigest()) if size else ('empty', '')
            size += len(data)
            if size > _LIMIT: return 'too_large', ''
            sha.update(data)
    except OSError as exc:
        return _error(exc), ''
    finally:
        os.close(fd)


def capture(info, root=Path('/proc')):
    """Capture only si_pid and up to two ancestors. Never claim proven identity."""
    event = {'type': 'signal', 'signal': info.si_signo, 'si_code': info.si_code,
             'sender_pid': info.si_pid, 'sender_uid': info.si_uid,
             'wall_ns': time.time_ns(), 'mono_ns': time.monotonic_ns(),
             'sender_known': info.si_code in _USER_CODES and info.si_pid > 0,
             'coverage_complete': False}
    if info.si_signo != signal.SIGTERM:
        event['capture_status'] = 'not_requested'; return event
    pid = info.si_pid if event['sender_known'] else 0
    sender = _snapshot(root, pid)
    event['sender'] = sender
    event['cmdline_sha256_status'] = 'not_visible'; event['cmdline_sha256'] = ''
    event['parent'] = {'proc_status': 'not_visible'}; event['grandparent'] = {'proc_status': 'not_visible'}
    if sender['proc_status'] != 'ok': return event
    event['cmdline_sha256_status'], event['cmdline_sha256'] = _digest_cmdline(root, pid)
    parent = _snapshot(root, sender['ppid']); event['parent'] = parent
    if parent['proc_status'] == 'ok':
        event['grandparent'] = _snapshot(root, parent['ppid'])
        parent_again = _snapshot(root, sender['ppid'])
        if parent_again['proc_status'] != 'ok' or _identity(parent) != _identity(parent_again):
            event['parent'] = {'pid': sender['ppid'], 'proc_status': 'changed_or_gone', 'identity_proven': False}
            event['grandparent'] = {'proc_status': 'unverified'}
    else:
        event['grandparent'] = {'proc_status': 'unverified'}
    sender_again = _snapshot(root, pid)
    if sender_again['proc_status'] != 'ok' or _identity(sender) != _identity(sender_again):
        event['sender'] = {'pid': pid, 'proc_status': 'changed_or_gone', 'identity_proven': False}
        event['cmdline_sha256_status'] = 'unverified'; event['cmdline_sha256'] = ''
        event['parent'] = {'proc_status': 'unverified'}; event['grandparent'] = {'proc_status': 'unverified'}
    return event
