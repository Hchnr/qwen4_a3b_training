"""Best-effort metadata for exactly one signal PID and its direct ancestors.

No argv, environment, socket, or unrelated process is inspected.  The PID may
have been reused before the first read, so a successful snapshot is not proof
of the process that sent a signal.  The caller must impose an external bound.
"""
import errno
import os
from pathlib import Path


def _status(exc):
    if isinstance(exc, OSError) and exc.errno in (errno.ENOENT, errno.ESRCH):return 'gone'
    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM):return 'permission'
    return 'unknown'


def _stat(root, pid):
    fd=os.open(root/str(pid)/'stat',os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:raw=os.read(fd,4096)
    finally:os.close(fd)
    text=raw.decode('utf8','replace');end=text.rfind(')')
    if end<0:raise ValueError('invalid stat')
    fields=text[end+2:].split()
    return {'state':fields[0],'ppid':int(fields[1]),'pgid':int(fields[2]),'starttime_ticks':int(fields[19])}


def _identity(value):return value['ppid'],value['pgid'],value['starttime_ticks']


def _one(root,pid):
    out={'pid':pid,'proc_status':'unknown','identity_proven':False}
    if type(pid) is not int or pid<=0:out['proc_status']='not_visible';return out
    try:
        first=_stat(root,pid)
        fd=os.open(root/str(pid)/'comm',os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
        try:comm=os.read(fd,64).rstrip(b'\n').decode('utf8','backslashreplace')
        finally:os.close(fd)
        try:namespace=os.readlink(root/str(pid)/'ns'/'pid');ns_status='ok'
        except OSError as exc:namespace='';ns_status=_status(exc)
        second=_stat(root,pid)
        if _identity(first)!=_identity(second):out['proc_status']='changed';return out
        allowed={'sshd','sshd-session','python','python3','bash','sh','zsh','systemd','sudo','timeout','tini'}
        safe_comm=comm if comm in allowed else 'other'
        out.update(second,comm=safe_comm,comm_status='allowlisted' if comm in allowed else 'redacted',
                   proc_status='ok',pid_ns_status=ns_status,pid_ns=namespace)
    except (OSError,ValueError,IndexError) as exc:out['proc_status']=_status(exc)
    return out


def capture_sender(pid, *, si_code, root=Path('/proc')):
    """Inspect only a user-signaled PID and at most two direct ancestors."""
    result={'status':'unknown','identity_proven':False,'sender':{'pid':pid,'proc_status':'not_visible'},
            'parent':{'proc_status':'not_visible'},'grandparent':{'proc_status':'not_visible'}}
    if type(pid) is not int or pid<=0 or type(si_code) is not int or si_code not in (0,-1,-6):
        result['reason']='sender_not_visible_or_not_user_signal';return result
    sender=_one(root,pid);result['sender']=sender
    if sender['proc_status']!='ok':result['reason']='sender_'+sender['proc_status'];return result
    parent=_one(root,sender['ppid']);result['parent']=parent
    if parent['proc_status']=='ok':
        result['grandparent']=_one(root,parent['ppid'])
        again=_one(root,sender['ppid'])
        if again['proc_status']!='ok' or _identity(parent)!=_identity(again):
            result['parent']={'pid':sender['ppid'],'proc_status':'changed_or_gone','identity_proven':False}
            result['grandparent']={'proc_status':'unverified'}
    again=_one(root,pid)
    if again['proc_status']!='ok' or _identity(sender)!=_identity(again):
        result.update(reason='sender_changed_or_gone',sender={'pid':pid,'proc_status':'changed_or_gone','identity_proven':False},
                      parent={'proc_status':'unverified'},grandparent={'proc_status':'unverified'})
        return result
    result.update(status='observed',reason='unverified_process_snapshot')
    return result


def main():
    import ctypes,json,signal,socket,sys
    if len(sys.argv)!=3:raise SystemExit(2)
    fd,parent=map(int,sys.argv[1:])
    if parent<=1 or os.getppid()!=parent:raise SystemExit(2)
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=parent:raise SystemExit(2)
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})
    sock=socket.socket(fileno=fd);sock.settimeout(3600);raw=b''
    while b'\n' not in raw and len(raw)<1024:
        part=sock.recv(1024-len(raw))
        if not part:return 0
        raw+=part
    if b'\n' not in raw:raise ValueError('invalid request')
    request=json.loads(raw.split(b'\n',1)[0])
    if request.get('kind')=='stop':return 0
    if request.get('kind')!='signal':raise ValueError('invalid request kind')
    result=capture_sender(request.get('sender_pid'),si_code=request.get('si_code'))
    result['coverage_complete']=False
    payload=(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n').encode()
    if len(payload)>4096:raise ValueError('snapshot too large')
    sock.settimeout(.1);sock.sendall(payload);return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:raise SystemExit(125)
