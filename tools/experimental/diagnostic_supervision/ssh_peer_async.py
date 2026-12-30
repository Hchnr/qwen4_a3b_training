"""Opt-in one-shot peer worker; the signal loop never waits for proc/network I/O."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


class PeerSampler:
    def __init__(self, base, node, event_fd, *, worker_script=None, timeout_seconds=.35, kill_grace=.05, trace_path=None):
        self.base=Path(base); self.node=node; self.timeout_seconds=timeout_seconds; self.kill_grace=kill_grace
        if node not in (0,1) or not 0 < timeout_seconds <= 1 or not 0 < kill_grace <= 1:
            raise ValueError('invalid peer worker configuration')
        self.status_path=self.base/f'peer-snapshot-status-node{node}.json'
        self.private_path=self.base/f'peer-snapshot-private-node{node}.json'
        self.status={'status':'unknown_pending','reason':'worker_active_or_not_sampled','worker_reaped':False,
                     'identity_proven':False,'endpoint_proven':False}
        fd=os.open(self.status_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        try:os.write(fd,(json.dumps(self.status,sort_keys=True)+'\n').encode());os.fsync(fd)
        finally:os.close(fd)
        parent,child=socket.socketpair();parent.setblocking(False)
        worker_script=Path(worker_script) if worker_script else Path(__file__).with_name('ssh_peer_worker.py')
        # Preserve TERM across exec so the worker can start sigwait before unmasking.
        previous_mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM})
        try:
            self.child=subprocess.Popen([sys.executable,str(worker_script),str(child.fileno()),str(event_fd),
                                         str(os.getpid()),str(self.private_path),str(node)] + ([str(trace_path)] if trace_path else []),
                                        pass_fds=(child.fileno(),event_fd),start_new_session=True,
                                        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                        env={})
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
            signal.pthread_sigmask(signal.SIG_SETMASK,previous_mask)
        self.sock=parent;self.pid=self.child.pid;self.pidfd=None
        try:self.pidfd=os.pidfd_open(self.pid)
        except OSError:pass  # direct, unreaped child PID is still pinned by parenthood
        self.submitted=False;self.closing=False;self.reaped=False;self.timed_out=False
        self.deadline=None;self.kill_deadline=None;self.term_sent=False;self.kill_sent=False
        self.buffer=b'';self.response=None;self.exit_status=None;self.reason='not_requested'
        self.started_ns=time.monotonic_ns();self.submitted_ns=None;self.reaped_ns=None
        self.submit_outcome='not_submitted';self.manager_signals=[]

    def _send_signal(self, sig):
        if self.reaped:return
        event={'signal':int(sig),'mono_ns':time.monotonic_ns(),'outcome':'unknown'}
        try:
            if self.pidfd is not None:signal.pidfd_send_signal(self.pidfd,sig)
            else:os.kill(self.pid,sig)  # child has not been waited on
            event['outcome']='sent'
        except ProcessLookupError:event['outcome']='gone'
        except OSError as exc:
            event['outcome']=type(exc).__name__;self.reason='worker_signal_unavailable'
        self.manager_signals.append(event)

    def submit(self, source_layer, event):
        if self.submitted or self.closing or self.reaped:return False
        if source_layer not in ('supervisor','shell'):raise ValueError('invalid source layer')
        payload=(json.dumps({'source_layer':source_layer,'event':event},sort_keys=True,separators=(',',':'))+'\n').encode()
        self.submitted=True;self.submitted_ns=time.monotonic_ns();self.deadline=time.monotonic()+self.timeout_seconds;self.reason='worker_pending'
        if len(payload)>8192:
            self.reason='request_too_large';self.submit_outcome='request_too_large';return False
        try:
            if self.sock.send(payload)!=len(payload):raise BlockingIOError('partial request')
            self.submit_outcome='sent';return True
        except (OSError,BlockingIOError):
            self.reason='request_unavailable';self.submit_outcome='request_unavailable';return False

    def close_idle(self):
        if self.submitted or self.closing or self.reaped:return
        self.closing=True;self.deadline=time.monotonic()+self.timeout_seconds
        try:self.sock.shutdown(socket.SHUT_WR)
        except OSError:pass

    def _read(self):
        if self.reaped:return
        while len(self.buffer)<=8192:
            try:data=self.sock.recv(8193-len(self.buffer))
            except BlockingIOError:break
            except OSError:
                if not self.timed_out and self.submit_outcome not in ('request_unavailable','request_too_large'):
                    self.reason='response_unavailable'
                break
            if not data:break
            self.buffer+=data
            while b'\n' in self.buffer:
                line,self.buffer=self.buffer.split(b'\n',1)
                try:
                    value=json.loads(line); kind=value.pop('kind',None)
                    if kind=='started':
                        if not self.submitted:
                            self.submitted=True;self.submitted_ns=time.monotonic_ns();self.deadline=time.monotonic()+self.timeout_seconds;self.reason='worker_pending';self.submit_outcome='trace_observed'
                        continue
                    allowed={'status','reason','source_layer','identity_proven','endpoint_proven','target_role','target_pid','target_starttime'}
                    if kind not in (None,'result') or not isinstance(value,dict) or set(value)-allowed or value.get('status') not in ('unknown','observed'):
                        raise ValueError('invalid response')
                    self.response=value
                except (ValueError,UnicodeError,TypeError,AttributeError):self.reason='invalid_response'
        if len(self.buffer)>8192:self.reason='response_too_large'

    def note_reaped(self,pid,wait_status):
        if pid!=self.pid or self.reaped:return False
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.timed_out=True
        self._read();self.reaped=True;self.exit_status=wait_status;self.reaped_ns=time.monotonic_ns()
        self.child.returncode=os.waitstatus_to_exitcode(wait_status)
        try:self.sock.close()
        except OSError:pass
        if self.pidfd is not None:os.close(self.pidfd);self.pidfd=None
        return True

    def poll(self):
        if self.reaped:return
        now=time.monotonic()
        if self.deadline is not None and now>=self.deadline and not self.term_sent:
            self.timed_out=True;self.reason='worker_timeout';self._send_signal(signal.SIGTERM)
            self.term_sent=True;self.kill_deadline=now+self.kill_grace
        self._read()
        try:
            pid,status=os.waitpid(self.pid,os.WNOHANG)
            if pid==self.pid:self.note_reaped(pid,status);return
        except ChildProcessError:
            # Do not infer a successful worker exit if another reaper consumed it.
            self.reaped=True;self.reason='worker_reaped_elsewhere';self.child.returncode=1
            try:self.sock.close()
            except OSError:pass
            if self.pidfd is not None:os.close(self.pidfd);self.pidfd=None
            return
        now=time.monotonic()
        if self.deadline is not None and now>=self.deadline and not self.term_sent:
            self.timed_out=True;self.reason='worker_timeout';self._send_signal(signal.SIGTERM)
            self.term_sent=True;self.kill_deadline=now+self.kill_grace
        if self.term_sent and not self.kill_sent and self.kill_deadline is not None and now>=self.kill_deadline:
            self._send_signal(signal.SIGKILL);self.kill_sent=True

    def owns(self,pid):return pid==self.pid and not self.reaped

    def final_status(self):
        if not self.reaped:
            return {'status':'unknown','reason':'worker_unreaped','worker_reaped':False,
                    'identity_proven':False,'endpoint_proven':False}
        if (self.closing and not self.submitted and not self.timed_out and self.exit_status is not None
                and os.WIFEXITED(self.exit_status) and os.WEXITSTATUS(self.exit_status)==0):
            return {'status':'not_requested','reason':'normal_shutdown','worker_reaped':True,
                    'identity_proven':False,'endpoint_proven':False}
        okay=(not self.timed_out and self.exit_status is not None and os.WIFEXITED(self.exit_status)
              and os.WEXITSTATUS(self.exit_status)==0 and self.response is not None)
        if okay:
            return {'status':self.response['status'],'reason':self.response.get('reason','unknown'),
                    'source_layer':self.response.get('source_layer'),'target_role':self.response.get('target_role'),
                    'worker_reaped':True,'identity_proven':False,'endpoint_proven':False}
        return {'status':'unknown','reason':'worker_timeout' if self.timed_out else (self.reason if self.reason!='worker_pending' else 'worker_failed'),
                'worker_reaped':True,'identity_proven':False,'endpoint_proven':False}

    def finalize_after_echild(self):
        if not self.reaped:raise RuntimeError('peer worker still unreaped')
        result=self.final_status()
        result.update(worker_pid=self.pid, worker_started_mono_ns=self.started_ns,
                      request_submitted_mono_ns=self.submitted_ns, worker_reaped_mono_ns=self.reaped_ns,
                      worker_exit_code=(os.WEXITSTATUS(self.exit_status) if self.exit_status is not None and os.WIFEXITED(self.exit_status) else None),
                      worker_exit_signal=(os.WTERMSIG(self.exit_status) if self.exit_status is not None and os.WIFSIGNALED(self.exit_status) else None),
                      worker_timed_out=self.timed_out,request_submit_outcome=self.submit_outcome,
                      manager_signals=self.manager_signals)
        temp=self.status_path.with_name(self.status_path.name+'.tmp')
        fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        try:os.write(fd,(json.dumps(result,sort_keys=True)+'\n').encode());os.fsync(fd)
        finally:os.close(fd)
        os.replace(temp,self.status_path)
        return result
