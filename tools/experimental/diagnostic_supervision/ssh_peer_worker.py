"""One-shot private SSH peer observer. Never prints endpoints or command lines."""
import ctypes
import json
import os
from pathlib import Path
import signal
import select
import socket
import sys
import threading
import time
from types import SimpleNamespace

from outer_signal_observer import capture
from ssh_peer_snapshot import snapshot

EVENT_FD = None

def phase(name, **details):
    if EVENT_FD is None:return
    try:
        record={'phase':name,'mono_ns':time.monotonic_ns(),'wall_ns':time.time_ns(),'worker_pid':os.getpid(),**details}
        write_all(EVENT_FD,(json.dumps(record,sort_keys=True,separators=(',',':'))+'\n').encode())
    except OSError:pass


def write_all(fd, data):
    done=0
    while done<len(data):
        count=os.write(fd,data[done:])
        if count<=0:raise OSError('short write')
        done+=count


def wait_for_term():
    # Only this worker is observed. A blocked /proc read cannot delay this
    # thread, although scheduling/GIL or blocked local log writes still can.
    try:
        info=signal.sigwaitinfo({signal.SIGTERM})
        phase('worker_signal',signal=int(info.si_signo),si_code=int(info.si_code),
              sender_pid=int(info.si_pid),sender_uid=int(info.si_uid))
    except BaseException as exc:
        phase('signal_wait_error',error_class=type(exc).__name__)
    # The main thread installed SIG_DFL before this thread started. Unmask only
    # here, then self-signal so waitpid still reports termination by SIGTERM.
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM})
    os.kill(os.getpid(),signal.SIGTERM)


def main():
    global EVENT_FD
    if len(sys.argv) not in (6,7):raise SystemExit(2)
    sock_fd,event_fd,parent_pid=map(int,sys.argv[1:4]);private_path=Path(sys.argv[4]);node=int(sys.argv[5])
    if parent_pid<=1 or node not in (0,1) or os.getppid()!=parent_pid:raise SystemExit(2)
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGTERM,0,0,0)!=0 or os.getppid()!=parent_pid:raise SystemExit(2)
    event_path=private_path.with_name(f'peer-worker-events-node{node}.jsonl')
    EVENT_FD=os.open(event_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
    phase('worker_start')
    # TERM was blocked before exec and remains blocked in every thread except
    # the sigwait thread immediately before self-termination.
    signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM})
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGINT,signal.SIGHUP})
    threading.Thread(target=wait_for_term,name='peer-term-observer',daemon=True).start()
    phase('signal_wait_ready')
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
        if request is None and closed:
            # EOF can precede parent reparenting/PDEATHSIG by a scheduler tick.
            time.sleep(.05)
            if os.getppid()!=parent_pid:
                # PDEATHSIG and socket EOF can race. Give the sigwait thread a
                # bounded chance to record the pending parent-death signal.
                phase('parent_gone_waiting_for_signal')
                time.sleep(.15)
                phase('parent_gone_signal_unobserved')
                # Preserve termination semantics even if PDEATHSIG was missed;
                # the fallback is marked, so self-signal is not attributed.
                signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM})
                os.kill(os.getpid(),signal.SIGTERM)
            phase('idle_shutdown');return 0
    layer=request.get('source_layer')
    phase('request_received',source_layer=layer)
    sock.settimeout(.1)
    sock.sendall((json.dumps({'kind':'started','source_layer':layer})+'\n').encode())
    if layer=='supervisor':
        raw_event=request['event'];info=SimpleNamespace(si_signo=int(raw_event['signal']),si_code=int(raw_event['si_code']),
                                                        si_pid=int(raw_event['sender_pid']),si_uid=int(raw_event['sender_uid']))
        phase('sender_capture_started')
        try:event=capture(info)
        except Exception as exc:
            event={'type':'signal','signal':info.si_signo,'si_code':info.si_code,'sender_pid':info.si_pid,
                   'sender_uid':info.si_uid,'capture_status':type(exc).__name__,'coverage_complete':False}
        phase('sender_capture_finished',sender_status=event.get('sender',{}).get('proc_status','unknown'))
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
            phase('socket_snapshot_started',target_role=role)
            observation=snapshot(pid,start,timeout_seconds=.15,expected_comm='sshd')
            phase('socket_snapshot_finished',snapshot_status=str(observation.get('status','unknown')))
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
    phase('response_ready',status=response['status'],reason=response['reason'])
    response['kind']='result'
    sock.settimeout(.1);sock.sendall((json.dumps(response,sort_keys=True,separators=(',',':'))+'\n').encode());phase('response_sent');return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        # Only exception class, never details: paths and process data can be sensitive.
        phase('worker_error',error_class=type(exc).__name__)
        raise SystemExit(125)
