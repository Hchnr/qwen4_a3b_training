"""CPU-only loopback tests; inspect only self-created child processes."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / 'tools/experimental/diagnostic_supervision/ssh_peer_snapshot.py'
spec = importlib.util.spec_from_file_location('ssh_peer_snapshot', SOURCE)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class SSHPeerSnapshotTest(unittest.TestCase):
    def connect_child(self, family=socket.AF_INET, count=1):
        listener = socket.socket(family, socket.SOCK_STREAM)
        if family == socket.AF_INET6: listener.bind(('::1',0))
        else: listener.bind(('127.0.0.1',0))
        listener.listen(count); self.addCleanup(listener.close)
        host,port=listener.getsockname()[:2]
        program = ('import socket,sys; '
                   'family=int(sys.argv[1]); host=sys.argv[2]; port=int(sys.argv[3]); count=int(sys.argv[4]); '
                   's=[socket.socket(family,socket.SOCK_STREAM) for _ in range(count)]; '
                   '[x.connect((host,port)) for x in s]; print("READY",flush=True); sys.stdin.read(1)')
        child = subprocess.Popen([sys.executable,'-c',program,str(int(family)),host,str(port),str(count),'dummy_secret_do_not_record'],
                                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        def cleanup():
            if child.poll() is None:
                child.terminate(); child.wait(timeout=5)
            for stream in (child.stdin,child.stdout,child.stderr):
                if stream is not None:stream.close()
        self.addCleanup(cleanup)
        conns=[listener.accept()[0] for _ in range(count)]
        for conn in conns:self.addCleanup(conn.close)
        self.assertEqual(child.stdout.readline(),b'READY\n')
        raw=Path(f'/proc/{child.pid}/stat').read_text();fields=raw[raw.rfind(')')+2:].split()
        start=int(fields[19]);comm=Path(f'/proc/{child.pid}/comm').read_text().strip()
        return child,start,comm,host,port

    def test_single_ipv4_socket_matches_only_target_fd(self):
        child,start,comm,host,port=self.connect_child()
        result=module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=1)
        self.assertEqual(result['status'],'observed',result)
        self.assertEqual(result['peer'],{'ip':host,'port':port})
        self.assertEqual(result['established_socket_count'],1)
        self.assertFalse(result['identity_proven']);self.assertFalse(result['endpoint_proven'])
        self.assertFalse(result['hard_timeout_enforced'])
        self.assertNotIn('dummy_secret_do_not_record',json.dumps(result))

    def test_multiple_established_sockets_are_ambiguous(self):
        child,start,comm,_,_=self.connect_child(count=2)
        result=module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=1)
        self.assertEqual(result['status'],'ambiguous',result)
        self.assertEqual(result['established_socket_count'],2)
        self.assertNotIn('peer',result)

    def test_ipv6_loopback_when_supported(self):
        try:child,start,comm,host,port=self.connect_child(family=socket.AF_INET6)
        except OSError as exc:self.skipTest(f'IPv6 loopback unavailable: {exc}')
        result=module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=1)
        self.assertEqual(result['status'],'observed',result)
        self.assertEqual(result['peer'],{'ip':host,'port':port})

    def test_wrong_starttime_and_comm_fail_closed(self):
        child,start,comm,_,_=self.connect_child()
        self.assertEqual(module.snapshot(child.pid,start+1,expected_comm=comm)['status'],'changed')
        self.assertEqual(module.snapshot(child.pid,start,expected_comm='definitely-not-sshd')['status'],'unexpected_comm')

    def test_pid_reuse_and_fd_reuse_do_not_report_peer(self):
        child,start,comm,_,_=self.connect_child()
        original_identity=module._identity; calls=0
        def reused(root,pid):
            nonlocal calls
            calls+=1; value=original_identity(root,pid)
            if calls>=2:value=dict(value,starttime_ticks=value['starttime_ticks']+1)
            return value
        with patch.object(module,'_identity',side_effect=reused):
            result=module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=1)
        self.assertEqual(result['status'],'changed');self.assertNotIn('peer',result)
        original_readlink=os.readlink; counts={}
        def changed_fd(path,*args,**kwargs):
            value=original_readlink(path,*args,**kwargs); key=str(path)
            if f'/proc/{child.pid}/fd/' in key and value.startswith('socket:['):
                counts[key]=counts.get(key,0)+1
                if counts[key]>=2:return 'socket:[0]'
            return value
        with patch.object(module.os,'readlink',side_effect=changed_fd):
            result=module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=1)
        self.assertEqual(result['status'],'no_established_socket',result);self.assertNotIn('peer',result)

    def test_changed_network_namespace_fails_closed(self):
        child,start,comm,_,_=self.connect_child()
        original_readlink=os.readlink; calls=0
        def changed_ns(path,*args,**kwargs):
            nonlocal calls
            value=original_readlink(path,*args,**kwargs)
            if str(path)==f'/proc/{child.pid}/ns/net':
                calls+=1
                if calls>=2:return 'net:[0]'
            return value
        with patch.object(module.os,'readlink',side_effect=changed_ns):
            result=module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=1)
        self.assertEqual(result['status'],'changed');self.assertNotIn('peer',result)

    def test_gone_and_resource_bounds(self):
        child,start,comm,_,_=self.connect_child()
        self.assertEqual(module.snapshot(child.pid,start,expected_comm=comm,max_fds=1)['status'],'too_many_fds')
        self.assertEqual(module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=1e-12)['status'],'timeout')
        self.assertEqual(module.snapshot(child.pid,start,expected_comm=comm,timeout_seconds=float('nan'))['status'],'invalid')
        child.terminate();child.wait(timeout=5)
        self.assertEqual(module.snapshot(child.pid,start,expected_comm=comm)['status'],'gone')

    def test_isolated_worker_matches_live_loopback_and_reaps(self):
        child,start,comm,host,port=self.connect_child()
        result=module.snapshot_isolated(child.pid,start,expected_comm=comm,timeout_seconds=1)
        self.assertEqual(result['status'],'observed',result)
        self.assertEqual(result['peer'],{'ip':host,'port':port})
        self.assertTrue(result['worker_reaped']);self.assertTrue(result['worker_wait_bounded'])
        self.assertNotIn('dummy_secret_do_not_record',json.dumps(result))

    def test_isolated_worker_timeout_is_bounded_and_reaped(self):
        def stuck(*_args,**_kwargs):time.sleep(30)
        before=time.monotonic()
        with patch.object(module,'snapshot',side_effect=stuck):
            result=module.snapshot_isolated(os.getpid(),1,timeout_seconds=.05)
        self.assertEqual(result['status'],'worker_timeout',result)
        self.assertTrue(result['worker_reaped']);self.assertLess(time.monotonic()-before,1.0)

    def test_isolated_worker_reports_unreaped_child_without_claiming_cleanup(self):
        def stuck(*_args,**_kwargs):time.sleep(30)
        child=None
        try:
            with patch.object(module,'snapshot',side_effect=stuck), \
                 patch.object(module.os,'waitpid',return_value=(0,0)), \
                 patch.object(module.os,'kill',return_value=None):
                result=module.snapshot_isolated(os.getpid(),1,timeout_seconds=.05)
            self.assertEqual(result['status'],'worker_cleanup_pending')
            self.assertEqual(result['sampling_status'],'worker_timeout')
            self.assertFalse(result['worker_reaped']);child=result['pending_child_pid']
            self.assertGreater(child,1)
        finally:
            if child is not None:
                try:os.kill(child,9)
                except ProcessLookupError:pass
                try:os.waitpid(child,0)
                except ChildProcessError:pass

    def test_ipv6_proc_word_order(self):
        self.assertEqual(module._endpoint('00000000000000000000000001000000:0016',True),{'ip':'::1','port':22})


if __name__ == '__main__':unittest.main()
