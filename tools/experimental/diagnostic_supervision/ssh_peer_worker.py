"""One-shot private SSH peer observer. Never prints endpoints or command lines."""
import ctypes
import json
import os
from pathlib import Path
import signal
import select
import socket
import sys
from types import SimpleNamespace

from outer_signal_observer import capture
from ssh_peer_snapshot import snapshot


def write_all(fd, data):
    done=0
    while done<len(data):
        count=os.write(fd,data[done:])
        if count<=0:raise OSError('short write')
        done+=count


def main():
    if len(sys.argv) not in (6,7):raise SystemExit(2)
    sock_fd,event_fd,parent_pid=map(int,sys.argv[1:4]);private_path=Path(sys.argv[4]);node=int(sys.argv[5])
    if parent_pid<=1 or node not in (0,1) or os.getppid()!=parent_pid:raise SystemExit(2)
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGTERM,0,0,0)!=0 or os.getppid()!=parent_pid:raise SystemExit(2)
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})
    sock=socket.socket(fileno=sock_fd);sock.setblocking(False);raw=b''; trace_buf=b''
    trace_fd=os.open(sys.argv[6],os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW) if len(sys.argv)==7 else None
    request=None
    while request is None:
        readable,_,_=select.select([sock],[],[],.025)
        closed=False
        if readable:
            part=sock.recv(8192-len(raw))
            if part:raw+=part
            else:closed=True
            if b'\n' in raw:request=json.loads(raw.split(b'\n',1)[0])
            elif len(raw)>=8192:raise ValueError('invalid request')
        # Only our own tracer log is read; supervisor-forwarded signals are ignored.
        if request is None and trace_fd is not None:
            part=os.read(trace_fd,65536)
            trace_buf+=part
            if len(trace_buf)>131072:raise ValueError('trace too large')
            while b'\n' in trace_buf:
                line,trace_buf=trace_buf.split(b'\n',1)
                try:event=json.loads(line)
                except (ValueError,UnicodeError):continue
                if event.get('type')=='signal' and event.get('signal')==signal.SIGTERM and event.get('sender_pid')!=parent_pid:
                    request={'source_layer':'shell','event':event};break
        if request is None and closed:return 0
    layer=request.get('source_layer')
    sock.settimeout(.1)
    sock.sendall((json.dumps({'kind':'started','source_layer':layer})+'\n').encode())
    if layer=='supervisor':
        raw_event=request['event'];info=SimpleNamespace(si_signo=int(raw_event['signal']),si_code=int(raw_event['si_code']),
                                                        si_pid=int(raw_event['sender_pid']),si_uid=int(raw_event['sender_uid']))
        try:event=capture(info)
        except Exception as exc:
            event={'type':'signal','signal':info.si_signo,'si_code':info.si_code,'sender_pid':info.si_pid,
                   'sender_uid':info.si_uid,'capture_status':type(exc).__name__,'coverage_complete':False}
        event.update(wall_ns=int(raw_event['wall_ns']),mono_ns=int(raw_event['mono_ns']),forwarded=bool(raw_event['forwarded']))
        write_all(event_fd,(json.dumps(event,sort_keys=True,separators=(',',':'))+'\n').encode());os.fsync(event_fd)
        candidates=[('parent',event.get('parent',{})),('grandparent',event.get('grandparent',{}))]
        sender_status=event.get('sender',{}).get('proc_status')
    elif layer=='shell':
        event=request['event'];candidates=[('parent',event.get('sender_parent',{})),('grandparent',event.get('sender_grandparent',{}))]
        sender_status=event.get('sender_proc_status')
    else:raise ValueError('invalid source layer')
    response={'status':'unknown','reason':'no_verified_sshd_snapshot','source_layer':layer,
              'identity_proven':False,'endpoint_proven':False}
    if sender_status=='ok':
        for role,item in candidates:
            pid=item.get('pid');start=item.get('starttime_ticks')
            if item.get('proc_status')!='ok' or item.get('comm')!='sshd' or type(pid) is not int or type(start) is not int or pid<=0 or start<=0:continue
            observation=snapshot(pid,start,timeout_seconds=.15,expected_comm='sshd')
            response.update(target_role=role,target_pid=pid,target_starttime=start)
            if observation.get('status')=='observed':
                # Endpoint is kept only in a root-owned private file; the socket
                # response and public event contain no IP, port, or inode.
                data={'status':'observed','source_layer':layer,'target_role':role,
                      'target_pid':pid,'target_starttime':start,'net_ns':observation.get('net_ns'),
                      'local':observation['local'],'peer':observation['peer'],
                      'identity_proven':False,'endpoint_proven':False}
                temp=private_path.with_name(private_path.name+'.tmp')
                fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
                try:write_all(fd,(json.dumps(data,sort_keys=True)+'\n').encode());os.fsync(fd)
                finally:os.close(fd)
                # Link without replacement: a stale private result cannot be overwritten.
                os.link(temp,private_path,follow_symlinks=False);os.unlink(temp)
                response.update(status='observed',reason='single_established_socket')
            else:response['reason']=str(observation.get('status','unknown'))
            break
    response['kind']='result'
    sock.settimeout(.1);sock.sendall((json.dumps(response,sort_keys=True,separators=(',',':'))+'\n').encode());return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:
        # No exception detail: it might include sensitive path/process data.
        raise SystemExit(125)
