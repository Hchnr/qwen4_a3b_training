"""Read-only, bounded prototype for matching one process' socket FDs to TCP peers.

This is not used by training. Call only for an explicitly captured sshd PID;
its result is an observation, not proof of the originating SSH session.
"""
import errno
import ipaddress
import math
import os
from pathlib import Path
import re
import time

_SOCKET = re.compile(r'^socket:\[([0-9]+)\]$')


def _error(exc):
    if isinstance(exc, OSError) and exc.errno in (errno.ENOENT, errno.ESRCH): return 'gone'
    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM): return 'permission'
    return 'unknown'


def _identity(root, pid):
    text = (root / str(pid) / 'stat').read_text(); close = text.rfind(')')
    if close < 0: raise ValueError('invalid proc stat')
    f = text[close+2:].split()
    return {'state': f[0], 'ppid': int(f[1]), 'starttime_ticks': int(f[19])}


def _endpoint(text, ipv6):
    host, port = text.split(':', 1); raw = bytes.fromhex(host)
    if ipv6:
        if len(raw) != 16: raise ValueError('invalid IPv6 entry')
        raw = b''.join(raw[i:i+4][::-1] for i in range(0,16,4))
    else:
        if len(raw) != 4: raise ValueError('invalid IPv4 entry')
        raw = raw[::-1]
    return {'ip': str(ipaddress.ip_address(raw)), 'port': int(port,16)}


def snapshot(pid, expected_starttime, *, root=Path('/proc'), expected_comm='sshd',
             timeout_seconds=.2, max_fds=256, max_bytes=8*1024*1024):
    """Inspect only PID's fd links and its net namespace TCP tables.

    The deadline is advisory between proc reads, not a hard syscall timeout.
    A caller on a signal-handling path needs an isolated, supervised worker.
    """
    result = {'status': 'unknown', 'target_pid': pid, 'identity_proven': False,
              'endpoint_proven': False, 'hard_timeout_enforced': False}
    if type(pid) is not int or pid <= 0 or type(expected_starttime) is not int or expected_starttime <= 0:
        result['status']='invalid'; return result
    if (not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 1 or
            not 1 <= max_fds <= 256 or not 1 <= max_bytes <= 8*1024*1024):
        result['status']='invalid'; return result
    deadline = time.monotonic() + timeout_seconds
    def timed_out(): return time.monotonic() >= deadline
    try:
        first = _identity(root,pid)
        if first['starttime_ticks'] != expected_starttime:
            result['status']='changed'; return result
        if first['state'] in ('Z','X','x'):
            result['status']='exited'; return result
        comm=(root/str(pid)/'comm').read_bytes()[:64].rstrip(b'\n').decode('utf-8','backslashreplace')
        if comm != expected_comm:
            result['status']='unexpected_comm'; return result
        try: netns=os.readlink(root/str(pid)/'ns'/'net')
        except OSError as exc:
            result['status']=_error(exc); return result
        if timed_out(): result['status']='timeout'; return result
        sockets={}; count=0
        with os.scandir(root/str(pid)/'fd') as entries:
            for entry in entries:
                count += 1
                if count > max_fds: result['status']='too_many_fds'; return result
                if timed_out(): result['status']='timeout'; return result
                try: link=os.readlink(entry.path)
                except FileNotFoundError: continue
                match=_SOCKET.fullmatch(link)
                if match: sockets[entry.name]=match.group(1)
        if not sockets:
            if _identity(root,pid)['starttime_ticks'] != expected_starttime or os.readlink(root/str(pid)/'ns'/'net') != netns:
                result['status']='changed'; return result
            result.update(status='no_socket',net_ns=netns); return result
        inodes=set(sockets.values()); matches={}; used=0; readable=0
        for name in ('tcp','tcp6'):
            path=root/str(pid)/'net'/name
            try:
                with path.open('rb') as stream:
                    readable += 1
                    for line in stream:
                        used += len(line)
                        if used > max_bytes: result['status']='too_large'; return result
                        if timed_out(): result['status']='timeout'; return result
                        cols=line.split()
                        if len(cols)<10 or cols[9].decode('ascii','ignore') not in inodes: continue
                        if cols[3] != b'01': continue  # ESTABLISHED only
                        local=_endpoint(cols[1].decode('ascii'),name=='tcp6')
                        peer=_endpoint(cols[2].decode('ascii'),name=='tcp6')
                        if peer['port'] == 0 or ipaddress.ip_address(peer['ip']).is_unspecified: continue
                        matches[cols[9].decode('ascii')]={'local':local,'peer':peer}
            except FileNotFoundError:
                if name=='tcp': result['status']='gone'; return result
            except PermissionError:
                result['status']='permission'; return result
        if not readable: result['status']='unknown'; return result
        if timed_out(): result['status']='timeout'; return result
        second=_identity(root,pid)
        if first['starttime_ticks'] != second['starttime_ticks'] or os.readlink(root/str(pid)/'ns'/'net') != netns:
            result['status']='changed'; return result
        # A descriptor can be closed/reused during the lookup. Keep only links
        # that still refer to the same inode after the table was read.
        verified=set()
        for fd,inode in sockets.items():
            if inode not in matches: continue
            try:
                if os.readlink(root/str(pid)/'fd'/fd)==f'socket:[{inode}]': verified.add(inode)
            except FileNotFoundError: pass
        if timed_out(): result['status']='timeout'; return result
        if _identity(root,pid)['starttime_ticks'] != expected_starttime:
            result['status']='changed'; return result
        result.update(target_starttime=first['starttime_ticks'],comm=comm,net_ns=netns,
                      socket_fd_count=len(sockets),established_socket_count=len(verified))
        if not verified: result['status']='no_established_socket'; return result
        if len(verified)!=1: result['status']='ambiguous'; return result
        inode=next(iter(verified));result.update(status='observed',socket_inode=inode,**matches[inode])
        return result
    except (OSError,ValueError,IndexError,UnicodeError) as exc:
        result['status']=_error(exc); return result


def snapshot_isolated(pid, expected_starttime, *, timeout_seconds=.2, expected_comm='sshd'):
    """Bound waiting on a private child; caller must reap any pending child before unlocking.

    This is an offline prototype and must be called only after forwarding the
    stop signal. OS scheduling and fork itself are not hard real-time bounded.
    """
    import json
    import select
    import signal
    if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 1:
        return {'status':'invalid','worker_reaped':True,'identity_proven':False,'endpoint_proven':False}
    try:
        if len(list(Path('/proc/self/task').iterdir())) != 1:
            return {'status':'not_single_threaded','worker_reaped':True,'identity_proven':False,'endpoint_proven':False}
        read_fd,write_fd=os.pipe2(os.O_CLOEXEC|os.O_NONBLOCK)
    except OSError as exc:
        return {'status':'worker_unavailable','error':type(exc).__name__,'worker_reaped':True,
                'identity_proven':False,'endpoint_proven':False}
    try: child=os.fork()
    except OSError as exc:
        os.close(read_fd);os.close(write_fd)
        return {'status':'worker_unavailable','error':type(exc).__name__,'worker_reaped':True,
                'identity_proven':False,'endpoint_proven':False}
    if child==0:
        try:
            os.close(read_fd)
            # This child must not retain inherited GPU locks or unrelated FDs.
            os.closerange(3,write_fd)
            os.closerange(write_fd+1, min(int(os.sysconf('SC_OPEN_MAX')), 1_048_576))
            signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})
            try: result=snapshot(pid,expected_starttime,timeout_seconds=timeout_seconds,expected_comm=expected_comm)
            except BaseException: result={'status':'worker_error','identity_proven':False,'endpoint_proven':False}
            payload=(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n').encode()
            if len(payload)>8192:os._exit(125)
            sent=0
            while sent<len(payload):
                count=os.write(write_fd,payload[sent:])
                if count<=0:os._exit(125)
                sent+=count
            os._exit(0)
        except BaseException:
            os._exit(125)
    os.close(write_fd); deadline=time.monotonic()+timeout_seconds; data=b''; timed_out=False
    try:
        while b'\n' not in data and len(data)<=8192:
            remaining=deadline-time.monotonic()
            if remaining<=0:timed_out=True;break
            try:ready,_,_=select.select([read_fd],[],[],remaining)
            except InterruptedError:continue
            if not ready:timed_out=True;break
            try:part=os.read(read_fd,8193-len(data))
            except BlockingIOError:continue
            if not part:break
            data+=part
    finally:
        os.close(read_fd)
    def reap_until(end):
        while time.monotonic()<end:
            try:
                waited,_=os.waitpid(child,os.WNOHANG)
                if waited==child:return True
            except ChildProcessError:return True
            time.sleep(.002)
        return False
    reaped=reap_until(time.monotonic()+.02)
    if not reaped:
        # Only this freshly forked, unreaped child is signalled.
        try:os.kill(child,signal.SIGTERM)
        except ProcessLookupError:pass
        reaped=reap_until(time.monotonic()+.05)
    if not reaped:
        try:os.kill(child,signal.SIGKILL)
        except ProcessLookupError:pass
        reaped=reap_until(time.monotonic()+.05)
    if timed_out:result={'status':'worker_timeout','identity_proven':False,'endpoint_proven':False}
    else:
        try:
            if len(data)>8192 or b'\n' not in data:raise ValueError('invalid worker result')
            result=json.loads(data.split(b'\n',1)[0])
            if not isinstance(result,dict):raise ValueError('invalid worker result')
        except (ValueError,UnicodeError):
            result={'status':'worker_error','identity_proven':False,'endpoint_proven':False}
    if not reaped:
        result={'status':'worker_cleanup_pending','sampling_status':result.get('status'),
                'pending_child_pid':child,'identity_proven':False,'endpoint_proven':False}
    result['worker_reaped']=reaped
    result['worker_wait_bounded']=True
    return result
