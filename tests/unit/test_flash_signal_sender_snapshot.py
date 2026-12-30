"""Privacy and race checks for the exact-sender, CPU-only /proc reader."""
import json
import os
from pathlib import Path
import sys
import tempfile
import socket
import subprocess
import time
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/experimental/diagnostic_supervision'))
import signal_sender_snapshot as probe
import ssh_peer_worker as worker


class SenderSnapshotTest(unittest.TestCase):
    def test_live_sender_and_direct_ancestors_are_unverified(self):
        out=probe.capture_sender(os.getpid(),si_code=0)
        self.assertEqual(out['status'],'observed');self.assertEqual(out['sender']['pid'],os.getpid())
        self.assertEqual(out['sender']['ppid'],os.getppid());self.assertFalse(out['identity_proven'])
        self.assertNotIn('cmdline',json.dumps(out));self.assertNotIn('environ',json.dumps(out))

    def test_missing_and_nonuser_sender_are_unknown(self):
        for pid,code in ((0,0),(-1,0),(1,99)):
            result=probe.capture_sender(pid,si_code=code)
            self.assertEqual(result['status'],'unknown');self.assertFalse(result['identity_proven'])
        with tempfile.TemporaryDirectory() as d:
            result=probe.capture_sender(123456,si_code=0,root=Path(d))
            self.assertEqual(result['reason'],'sender_gone')

    def test_process_reuse_or_changed_ancestry_fails_closed(self):
        sender={'pid':7,'ppid':8,'pgid':7,'starttime_ticks':100,'proc_status':'ok'}
        parent={'pid':8,'ppid':9,'pgid':8,'starttime_ticks':200,'proc_status':'ok'}
        grand={'pid':9,'ppid':1,'pgid':9,'starttime_ticks':300,'proc_status':'ok'}
        replaced={**sender,'starttime_ticks':101}
        with patch.object(probe,'_one',side_effect=[sender,parent,grand,parent,replaced]):
            result=probe.capture_sender(7,si_code=0)
        self.assertEqual(result['reason'],'sender_changed_or_gone')
        self.assertEqual(result['parent']['proc_status'],'unverified')
        parent2={**parent,'starttime_ticks':201}
        with patch.object(probe,'_one',side_effect=[sender,parent,grand,parent2,sender]):
            result=probe.capture_sender(7,si_code=0)
        self.assertEqual(result['parent']['proc_status'],'changed_or_gone')
        self.assertEqual(result['grandparent']['proc_status'],'unverified')
        self.assertFalse(result['identity_proven'])

    def test_prestarted_real_helper_returns_live_sender_snapshot(self):
        parent,child=socket.socketpair();parent.settimeout(2)
        helper=ROOT/'tools/experimental/diagnostic_supervision/signal_sender_snapshot.py'
        process=subprocess.Popen([sys.executable,str(helper),str(child.fileno()),str(os.getpid())],
                                 pass_fds=(child.fileno(),),env={},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        child.close()
        try:
            request={'kind':'signal','sender_pid':os.getpid(),'si_code':0}
            parent.sendall((json.dumps(request)+'\n').encode())
            raw=b''
            while b'\n' not in raw:
                part=parent.recv(4096)
                if not part:self.fail('helper closed before snapshot')
                raw+=part
            result=json.loads(raw);self.assertEqual(result['status'],'observed')
            self.assertEqual(result['sender']['pid'],os.getpid())
            self.assertFalse(result['identity_proven']);self.assertFalse(result['coverage_complete'])
            self.assertEqual(process.wait(timeout=2),0)
        finally:
            parent.close()
            if process.poll() is None:process.kill();process.wait(timeout=2)

    def test_blocked_probe_ipc_is_bounded_and_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'events.jsonl';fd=os.open(path,os.O_CREAT|os.O_WRONLY|os.O_APPEND,0o600)
            left,right=socket.socketpair();left.setblocking(False)
            old_fd,old_socket=worker.EVENT_FD,worker.PROBE_SOCKET
            worker.EVENT_FD,worker.PROBE_SOCKET=fd,left
            try:
                started=time.monotonic()
                worker.snapshot_signal_sender(SimpleNamespace(si_pid=os.getpid(),si_code=0))
                elapsed=time.monotonic()-started
                self.assertLess(elapsed,.4)
                row=json.loads(path.read_text())
                self.assertEqual(row['reason'],'probe_timeout');self.assertEqual(row['status'],'unknown')
                self.assertFalse(row['identity_proven']);self.assertFalse(row['coverage_complete'])
            finally:
                worker.EVENT_FD,worker.PROBE_SOCKET=old_fd,old_socket
                left.close();right.close();os.close(fd)

    def test_closed_probe_ipc_is_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'events.jsonl';fd=os.open(path,os.O_CREAT|os.O_WRONLY|os.O_APPEND,0o600)
            left,right=socket.socketpair();left.setblocking(False);right.close()
            old_fd,old_socket=worker.EVENT_FD,worker.PROBE_SOCKET
            worker.EVENT_FD,worker.PROBE_SOCKET=fd,left
            try:
                worker.snapshot_signal_sender(SimpleNamespace(si_pid=os.getpid(),si_code=0))
                row=json.loads(path.read_text());self.assertEqual(row['status'],'unknown')
                self.assertEqual(row['reason'],'probe_unavailable_or_invalid')
            finally:
                worker.EVENT_FD,worker.PROBE_SOCKET=old_fd,old_socket
                left.close();os.close(fd)

    def test_truncated_or_sensitive_helper_response_is_not_logged(self):
        for payload in (b'{bad\n', json.dumps({'status':'observed','reason':'unverified_process_snapshot',
                        'identity_proven':False,'coverage_complete':False,
                        'sender':{'pid':1,'proc_status':'ok','cmdline':'secret-value'},
                        'parent':{'proc_status':'not_visible'},'grandparent':{'proc_status':'not_visible'}}).encode()+b'\n'):
            with self.subTest(payload_type=len(payload)), tempfile.TemporaryDirectory() as d:
                path=Path(d)/'events';fd=os.open(path,os.O_CREAT|os.O_WRONLY|os.O_APPEND,0o600)
                left,right=socket.socketpair();left.setblocking(False)
                old_fd,old_socket=worker.EVENT_FD,worker.PROBE_SOCKET
                worker.EVENT_FD,worker.PROBE_SOCKET=fd,left
                def respond():
                    right.recv(1024);right.sendall(payload)
                thread=threading.Thread(target=respond);thread.start()
                try:
                    worker.snapshot_signal_sender(SimpleNamespace(si_pid=os.getpid(),si_code=0))
                    thread.join(timeout=1);self.assertFalse(thread.is_alive())
                    row=json.loads(path.read_text());self.assertEqual(row['status'],'unknown')
                    self.assertNotIn('secret-value',path.read_text());self.assertNotIn('cmdline',path.read_text())
                finally:
                    worker.EVENT_FD,worker.PROBE_SOCKET=old_fd,old_socket
                    left.close();right.close();os.close(fd)

    def test_untrusted_comm_is_redacted_and_no_argv_or_env_opened(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'77';p.mkdir();(p/'ns').mkdir()
            fields=['S','1','77']+['0']*16+['123']
            (p/'stat').write_text('77 (anything) '+' '.join(fields)+'\n')
            (p/'comm').write_text('secret-non-allowlisted\n')
            (p/'ns'/'pid').symlink_to('pid:[123]')
            (p/'cmdline').write_text('never-read-cmdline')
            (p/'environ').write_text('never-read-environment')
            out=probe._one(root,77)
            self.assertEqual(out['proc_status'],'ok');self.assertEqual(out['comm'],'other')
            self.assertEqual(out['comm_status'],'redacted')
            data=json.dumps(out)
            for secret in ('secret-non-allowlisted','never-read-cmdline','never-read-environment'):
                self.assertNotIn(secret,data)


if __name__=='__main__':unittest.main()
