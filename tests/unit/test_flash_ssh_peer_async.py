"""CPU-only tests of a private, single-target asynchronous peer worker."""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/experimental/diagnostic_supervision'))
from ssh_peer_async import PeerSampler


class PeerAsyncTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='flash-peer-async-');self.base=Path(self.tmp.name).resolve()
        self.event_fd=os.open(self.base/'events.jsonl',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        self.sampler=None;self.children=[]
    def tearDown(self):
        if self.sampler is not None and not self.sampler.reaped:
            try:os.kill(self.sampler.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            try:
                pid,status=os.waitpid(self.sampler.pid,0);self.sampler.note_reaped(pid,status)
            except ChildProcessError:pass
        os.close(self.event_fd)
        for p in self.children:
            if p.poll() is None:p.terminate();p.wait(timeout=5)
            for stream in (p.stdin,p.stdout,p.stderr):
                if stream is not None:stream.close()
        self.tmp.cleanup()
    def drive(self,timeout=3):
        end=time.monotonic()+timeout
        while time.monotonic()<end and not self.sampler.reaped:
            self.sampler.poll();time.sleep(.005)
        self.assertTrue(self.sampler.reaped,'worker did not reap')
        return self.sampler.finalize_after_echild()
    def sshd_like(self):
        listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);self.addCleanup(listener.close)
        host,port=listener.getsockname()
        program=('import ctypes,socket,sys; ctypes.CDLL(None).prctl(15,b"sshd",0,0,0); '
                 's=socket.socket(); s.connect((sys.argv[1],int(sys.argv[2]))); print("READY",flush=True); sys.stdin.read(1)')
        p=subprocess.Popen([sys.executable,'-c',program,host,str(port),'dummy_secret_do_not_record'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.children.append(p);conn,_=listener.accept();self.addCleanup(conn.close)
        self.assertEqual(p.stdout.readline(),b'READY\n')
        raw=Path(f'/proc/{p.pid}/stat').read_text();fields=raw[raw.rfind(')')+2:].split()
        self.assertEqual(Path(f'/proc/{p.pid}/comm').read_text().strip(),'sshd')
        return p,int(fields[19]),host,port
    def fake_worker(self,body):
        path=self.base/'fake_worker.py';path.write_text(body);return path
    def test_observed_endpoint_is_private_and_worker_does_not_inherit_lock(self):
        target,start,host,port=self.sshd_like()
        lockpath=self.base/'dummy-gpu.lock';lockfd=os.open(lockpath,os.O_RDWR|os.O_CREAT,0o600)
        try:
            fcntl.flock(lockfd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            os.set_inheritable(lockfd,True)
            self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1)
            # Inspect only our own worker's FDs; it must not inherit GPU locks.
            links=[]
            for fd in Path(f'/proc/{self.sampler.pid}/fd').iterdir():
                try:links.append(os.readlink(fd))
                except FileNotFoundError:pass
            self.assertNotIn(str(lockpath),links)
            ready=self.base/'peer-worker-events-node0.jsonl';deadline=time.monotonic()+2
            while time.monotonic()<deadline:
                if ready.exists() and 'signal_wait_ready' in ready.read_text():break
                time.sleep(.005)
            children=(Path(f'/proc/{self.sampler.pid}/task/{self.sampler.pid}/children').read_text().split())
            self.assertEqual(len(children),1)
            helper_links=[]
            for descriptor in Path(f'/proc/{children[0]}/fd').iterdir():
                try:helper_links.append(os.readlink(descriptor))
                except FileNotFoundError:pass
            self.assertNotIn(str(lockpath),helper_links)
            event={'sender_proc_status':'ok','sender_parent':{'pid':target.pid,'starttime_ticks':start,'comm':'sshd','proc_status':'ok'}}
            self.assertTrue(self.sampler.submit('shell',event))
            result=self.drive();self.assertEqual(result['status'],'observed',result)
            private=self.base/'peer-snapshot-private-node0.json';self.assertEqual(stat.S_IMODE(private.stat().st_mode),0o600)
            data=json.loads(private.read_text());self.assertEqual(data['peer'],{'ip':host,'port':port})
            public=(self.base/'peer-snapshot-status-node0.json').read_text()
            self.assertNotIn(host,public);self.assertNotIn(str(port),public)
            self.assertNotIn('dummy_secret_do_not_record',public+private.read_text())
            self.assertFalse(result['identity_proven']);self.assertFalse(result['endpoint_proven'])
            self.assertEqual(result['worker_exit_code'],0);self.assertIsNone(result['worker_exit_signal'])
            stages=(self.base/'peer-worker-events-node0.jsonl').read_text()
            self.assertIn('socket_snapshot_started',stages);self.assertIn('socket_snapshot_finished',stages)
            self.assertNotIn(host,stages);self.assertNotIn(str(port),stages)
            self.assertEqual(stat.S_IMODE((self.base/'peer-worker-events-node0.jsonl').stat().st_mode),0o600)
        finally:os.close(lockfd)
    def test_trace_log_triggers_private_socket_observation(self):
        target,start,host,port=self.sshd_like()
        trace=self.base/'trace.jsonl';trace.touch(mode=0o600)
        self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1,trace_path=trace)
        event={'type':'signal','signal':signal.SIGTERM,'sender_pid':target.pid + 100000,
               'sender_proc_status':'ok','sender_parent':{'pid':target.pid,'starttime_ticks':start,
               'comm':'sshd','proc_status':'ok'}}
        with trace.open('a') as f:f.write(json.dumps(event)+'\n')
        result=self.drive();self.assertEqual(result['status'],'observed',result)
        self.assertEqual(result['source_layer'],'shell')
        private=json.loads((self.base/'peer-snapshot-private-node0.json').read_text())
        self.assertEqual(private['peer'],{'ip':host,'port':port})

    def test_worker_sigwait_records_sender_and_keeps_signal_exit(self):
        self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1)
        events=self.base/'peer-worker-events-node0.jsonl';end=time.monotonic()+2
        while time.monotonic()<end:
            if events.exists() and 'signal_wait_ready' in events.read_text():break
            time.sleep(.005)
        self.assertTrue(events.exists());os.kill(self.sampler.pid,signal.SIGTERM)
        result=self.drive();self.assertEqual(result['worker_exit_signal'],signal.SIGTERM)
        rows=[json.loads(line) for line in events.read_text().splitlines()]
        sig=[x for x in rows if x['phase']=='worker_signal']
        self.assertEqual(len(sig),1);self.assertEqual(sig[0]['sender_pid'],os.getpid())
        self.assertEqual(sig[0]['sender_uid'],os.getuid());self.assertEqual(sig[0]['signal'],signal.SIGTERM)
        snapshots=[x for x in rows if x['phase']=='sender_snapshot']
        self.assertEqual(len(snapshots),1)
        if 'snapshot' in snapshots[0]:
            observed=snapshots[0]['snapshot']
            self.assertEqual(observed['status'],'observed');self.assertEqual(observed['sender']['pid'],os.getpid())
            self.assertFalse(observed['identity_proven']);self.assertFalse(observed['coverage_complete'])
        else:
            self.assertEqual(snapshots[0]['status'],'unknown')
            self.assertIn(snapshots[0]['reason'],('probe_timeout','probe_unavailable_or_invalid','probe_unavailable'))
            self.assertFalse(snapshots[0]['identity_proven'])
        self.assertFalse(result['identity_proven']);self.assertEqual(result['manager_signals'],[])

    def test_term_immediately_after_spawn_is_captured(self):
        self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1)
        os.kill(self.sampler.pid,signal.SIGTERM);result=self.drive()
        self.assertEqual(result['worker_exit_signal'],signal.SIGTERM)
        events=self.base/'peer-worker-events-node0.jsonl'
        rows=[json.loads(line) for line in events.read_text().splitlines()]
        sig=[x for x in rows if x['phase']=='worker_signal']
        self.assertEqual(len(sig),1);self.assertEqual(sig[0]['sender_pid'],os.getpid())

    def test_manager_timeout_term_observed_and_attributed_to_manager(self):
        target,start,_,_=self.sshd_like();marker=self.base/'timeout-snapshot.blocked'
        script=self.fake_worker('import sys,time,pathlib\n'
                                f'sys.path.insert(0,{str(ROOT/"tools/experimental/diagnostic_supervision")!r})\n'
                                'import ssh_peer_worker as worker\n'
                                'def blocked(*a,**k):\n'
                                f' pathlib.Path({str(marker)!r}).write_text("ready")\n'
                                ' time.sleep(5)\n'
                                'worker.snapshot=blocked\nworker.main()\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=script,timeout_seconds=.4,kill_grace=.2)
        event={'sender_proc_status':'ok','sender_parent':{'pid':target.pid,'starttime_ticks':start,'comm':'sshd','proc_status':'ok'}}
        self.assertTrue(self.sampler.submit('shell',event));end=time.monotonic()+2
        while not marker.exists() and time.monotonic()<end:time.sleep(.005)
        self.assertTrue(marker.exists());result=self.drive()
        self.assertEqual(result['status'],'unknown');self.assertTrue(result['worker_timed_out'])
        self.assertEqual(result['manager_signals'][0]['signal'],signal.SIGTERM)
        self.assertEqual(result['worker_exit_signal'],signal.SIGTERM)
        rows=[json.loads(line) for line in (self.base/'peer-worker-events-node0.jsonl').read_text().splitlines()]
        sig=[x for x in rows if x['phase']=='worker_signal']
        self.assertEqual(len(sig),1);self.assertEqual(sig[0]['sender_pid'],os.getpid())

    def test_parent_death_term_is_observed_when_worker_alive(self):
        marker=self.base/'parent-worker.pid';events=self.base/'peer-worker-events-node0.jsonl'
        code=('import os,sys,time\nfrom pathlib import Path\n'
              'sys.path.insert(0,sys.argv[1])\nfrom ssh_peer_async import PeerSampler\n'
              'base=Path(sys.argv[2]);fd=os.open(base/"parent-events",os.O_CREAT|os.O_WRONLY,0o600)\n'
              'worker=PeerSampler(base,0,fd,timeout_seconds=1)\n'
              '(base/"parent-worker.pid").write_text(str(worker.pid))\nwhile True:time.sleep(.1)\n')
        parent=subprocess.Popen([sys.executable,'-c',code,str(ROOT/'tools/experimental/diagnostic_supervision'),str(self.base)])
        end=time.monotonic()+3
        try:
            while time.monotonic()<end:
                if marker.exists() and events.exists() and 'signal_wait_ready' in events.read_text():break
                time.sleep(.005)
            self.assertTrue(marker.exists());self.assertIn('signal_wait_ready',events.read_text())
            worker_pid=int(marker.read_text());pidfd=os.pidfd_open(worker_pid)
            try:
                parent.kill();parent.wait(timeout=5);end=time.monotonic()+2
                while time.monotonic()<end:
                    rows=[json.loads(line) for line in events.read_text().splitlines()]
                    sig=[x for x in rows if x['phase']=='worker_signal']
                    if sig:break
                    time.sleep(.01)
                self.assertEqual(len(sig),1);self.assertEqual(sig[0]['signal'],signal.SIGTERM)
            finally:
                try:signal.pidfd_send_signal(pidfd,signal.SIGKILL)
                except ProcessLookupError:pass
                os.close(pidfd)
        finally:
            if parent.poll() is None:parent.kill();parent.wait(timeout=5)

    def test_short_lived_sender_never_becomes_proven_identity(self):
        self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1)
        events=self.base/'peer-worker-events-node0.jsonl';deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            if events.exists() and 'signal_wait_ready' in events.read_text():break
            time.sleep(.005)
        sender=subprocess.Popen([sys.executable,'-c','import os,signal,sys;os.kill(int(sys.argv[1]),signal.SIGTERM)',str(self.sampler.pid)])
        sender.wait(timeout=2);self.assertEqual(sender.returncode,0)
        result=self.drive();self.assertEqual(result['worker_exit_signal'],signal.SIGTERM)
        rows=[json.loads(line) for line in events.read_text().splitlines()]
        sig=[row for row in rows if row['phase']=='worker_signal']
        self.assertEqual(len(sig),1);self.assertEqual(sig[0]['sender_pid'],sender.pid)
        snapshots=[row for row in rows if row['phase']=='sender_snapshot'];self.assertEqual(len(snapshots),1)
        snapshot=snapshots[0].get('snapshot',snapshots[0]);self.assertFalse(snapshot['identity_proven'])
        self.assertFalse(snapshot['coverage_complete'])

    def test_worker_sigkill_is_not_claimed_captured(self):
        self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1)
        events=self.base/'peer-worker-events-node0.jsonl';end=time.monotonic()+2
        while time.monotonic()<end:
            if events.exists() and 'signal_wait_ready' in events.read_text():break
            time.sleep(.005)
        os.kill(self.sampler.pid,signal.SIGKILL);result=self.drive()
        self.assertEqual(result['worker_exit_signal'],signal.SIGKILL)
        self.assertNotIn('worker_signal',events.read_text());self.assertFalse(result['identity_proven'])

    def test_term_interrupts_worker_blocked_in_socket_snapshot(self):
        target,start,_,_=self.sshd_like();marker=self.base/'snapshot.blocked'
        script=self.fake_worker('import sys,time,pathlib\n'
                                f'sys.path.insert(0,{str(ROOT/"tools/experimental/diagnostic_supervision")!r})\n'
                                'import ssh_peer_worker as worker\n'
                                'def blocked(*a,**k):\n'
                                f' pathlib.Path({str(marker)!r}).write_text("ready")\n'
                                ' time.sleep(5)\n'
                                'worker.snapshot=blocked\nworker.main()\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=script,timeout_seconds=1)
        event={'sender_proc_status':'ok','sender_parent':{'pid':target.pid,'starttime_ticks':start,'comm':'sshd','proc_status':'ok'}}
        self.assertTrue(self.sampler.submit('shell',event));end=time.monotonic()+2
        while not marker.exists() and time.monotonic()<end:time.sleep(.005)
        self.assertTrue(marker.exists());start_time=time.monotonic();os.kill(self.sampler.pid,signal.SIGTERM)
        result=self.drive();self.assertLess(time.monotonic()-start_time,.5);self.assertEqual(result['worker_exit_signal'],signal.SIGTERM)
        rows=[json.loads(line) for line in (self.base/'peer-worker-events-node0.jsonl').read_text().splitlines()]
        sig=[x for x in rows if x['phase']=='worker_signal']
        self.assertEqual(len(sig),1);self.assertEqual(sig[0]['sender_pid'],os.getpid())

    def test_non_sshd_ancestor_is_unknown(self):
        self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1)
        event={'sender_proc_status':'ok','sender_parent':{'pid':os.getpid(),'starttime_ticks':1,'comm':'not-sshd','proc_status':'ok'}}
        self.assertTrue(self.sampler.submit('shell',event));result=self.drive()
        self.assertEqual(result['status'],'unknown');self.assertEqual(result['reason'],'no_verified_sshd_snapshot')
        self.assertFalse((self.base/'peer-snapshot-private-node0.json').exists())
    def test_timeout_escalates_and_reaps_without_blocking_polls(self):
        marker=self.base/'worker.ready'
        fake=self.fake_worker('import pathlib,signal,time\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
                              f'pathlib.Path({str(marker)!r}).write_text("ready")\nwhile True:time.sleep(.1)\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=fake,timeout_seconds=.15,kill_grace=.05)
        end=time.monotonic()+1
        while not marker.exists() and time.monotonic()<end:time.sleep(.005)
        self.assertTrue(marker.exists());self.assertTrue(self.sampler.submit('shell',{}))
        start=time.monotonic();result=self.drive();self.assertLess(time.monotonic()-start,1)
        self.assertEqual(result['status'],'unknown');self.assertEqual(result['reason'],'worker_timeout')
        self.assertTrue(result['worker_reaped']);self.assertTrue(result['worker_timed_out'])
        self.assertEqual(result['worker_exit_signal'],signal.SIGKILL)
    def test_unreaped_worker_is_unknown_and_status_remains_pending(self):
        marker=self.base/'worker.ready'
        fake=self.fake_worker('import pathlib,signal,time\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
                              f'pathlib.Path({str(marker)!r}).write_text("ready")\nwhile True:time.sleep(.1)\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=fake,timeout_seconds=.05,kill_grace=.05)
        end=time.monotonic()+1
        while not marker.exists() and time.monotonic()<end:time.sleep(.005)
        self.assertTrue(marker.exists());self.assertTrue(self.sampler.submit('shell',{}))
        original=self.sampler._send_signal;self.sampler._send_signal=lambda _sig:None
        end=time.monotonic()+.2
        while time.monotonic()<end:self.sampler.poll();time.sleep(.005)
        result=self.sampler.final_status();self.assertEqual(result['status'],'unknown');self.assertFalse(result['worker_reaped'])
        self.assertEqual(json.loads(self.sampler.status_path.read_text())['status'],'unknown_pending')
        with self.assertRaises(RuntimeError):self.sampler.finalize_after_echild()
        self.sampler._send_signal=original;original(signal.SIGKILL);self.drive()
    def test_worker_external_signal_records_exit_without_identity_claim(self):
        marker=self.base/'worker.ready'
        fake=self.fake_worker('import pathlib,time,signal\n'
                              'signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM})\n'
                              f'pathlib.Path({str(marker)!r}).write_text("ready")\nwhile True:time.sleep(.1)\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=fake,timeout_seconds=1)
        end=time.monotonic()+1
        while not marker.exists() and time.monotonic()<end:time.sleep(.005)
        self.assertTrue(marker.exists());os.kill(self.sampler.pid,signal.SIGTERM)
        result=self.drive()
        self.assertEqual(result['status'],'unknown');self.assertEqual(result['worker_exit_signal'],signal.SIGTERM)
        self.assertIsNone(result['worker_exit_code']);self.assertFalse(result['identity_proven'])
        self.assertEqual(result['manager_signals'],[])

    def test_failed_request_reason_survives_closed_response_and_worker_exit(self):
        marker=self.base/'worker.ready'
        fake=self.fake_worker('import pathlib,socket,sys,time\n'
                              'socket.socket(fileno=int(sys.argv[1])).close()\n'
                              f'pathlib.Path({str(marker)!r}).write_text("ready")\n'
                              'time.sleep(.12)\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=fake,timeout_seconds=1)
        end=time.monotonic()+1
        while not marker.exists() and time.monotonic()<end:time.sleep(.005)
        self.assertTrue(marker.exists());self.assertFalse(self.sampler.submit('supervisor',{}))
        result=self.drive()
        self.assertEqual(result['status'],'unknown');self.assertEqual(result['reason'],'request_unavailable')
        self.assertEqual(result['request_submit_outcome'],'request_unavailable')
        self.assertEqual(result['manager_signals'],[]);self.assertEqual(result['worker_exit_code'],0)

    def test_failed_request_does_not_immediately_term_worker(self):
        marker=self.base/'worker.ready'
        fake=self.fake_worker('import pathlib,socket,sys,time,signal\n'
                              'signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM})\n'
                              'socket.socket(fileno=int(sys.argv[1])).close()\n'
                              f'pathlib.Path({str(marker)!r}).write_text("ready")\nwhile True:time.sleep(.1)\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=fake,timeout_seconds=.3,kill_grace=.05)
        end=time.monotonic()+1
        while not marker.exists() and time.monotonic()<end:time.sleep(.005)
        self.assertTrue(marker.exists());self.assertFalse(self.sampler.submit('supervisor',{}))
        for _ in range(10):self.sampler.poll();time.sleep(.005)
        self.assertFalse(self.sampler.reaped);self.assertEqual(self.sampler.manager_signals,[])
        result=self.drive()
        self.assertEqual(result['status'],'unknown');self.assertEqual(result['request_submit_outcome'],'request_unavailable')
        self.assertEqual(result['manager_signals'][0]['signal'],signal.SIGTERM)
        self.assertEqual(result['manager_signals'][0]['outcome'],'sent')
        self.assertGreaterEqual(result['manager_signals'][0]['mono_ns']-result['request_submitted_mono_ns'],250_000_000)
        self.assertEqual(result['worker_exit_signal'],signal.SIGTERM)

    def test_truncated_response_is_unknown(self):
        fake=self.fake_worker('import socket,sys\ns=socket.socket(fileno=int(sys.argv[1]));s.recv(8192);s.sendall(b"{bad\\n")\n')
        self.sampler=PeerSampler(self.base,0,self.event_fd,worker_script=fake,timeout_seconds=1)
        self.assertTrue(self.sampler.submit('shell',{}));result=self.drive()
        self.assertEqual(result['status'],'unknown');self.assertEqual(result['reason'],'invalid_response')
    def test_normal_idle_worker_reaps_without_sampling(self):
        self.sampler=PeerSampler(self.base,0,self.event_fd,timeout_seconds=1);self.sampler.close_idle();result=self.drive()
        self.assertEqual(result['status'],'not_requested');self.assertTrue(result['worker_reaped'])


if __name__=='__main__':unittest.main()
