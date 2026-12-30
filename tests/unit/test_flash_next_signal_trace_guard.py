"""CPU-only contracts for the optional torchrun signal tracer and rank guard."""
import ctypes
import fcntl
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUPERVISION = ROOT / 'tools/experimental/diagnostic_supervision'
PROXY_SOURCE = SUPERVISION / 'signal_trace_proxy.c'
GUARD_SOURCE = SUPERVISION / 'runtime_guard.py'

FAKE_AGENT = r'''import os, signal, subprocess, sys
signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT})
root=os.path.dirname(__file__)
if os.environ.get('FAKE_BAD_PARENT')=='1':
 p=subprocess.Popen([sys.executable,os.path.join(root,'fake_middle.py')])
 sys.exit(p.wait())
ps=[]
for rank in range(2):
 env=dict(os.environ,LOCAL_RANK=str(rank))
 ps.append(subprocess.Popen([sys.executable,os.path.join(root,'fake_rank.py')],env=env))
rc=[p.wait() for p in ps]
sys.exit(0 if rc==[0,0] else 1)
'''
FAKE_MIDDLE = r'''import os,subprocess,sys
p=subprocess.Popen([sys.executable,os.path.join(os.path.dirname(__file__),'fake_rank.py')],env=dict(os.environ,LOCAL_RANK='0'))
sys.exit(p.wait())
'''
FAKE_RANK = r'''import json,os,signal,socket,time
if os.environ.get('FAKE_IGNORE_TERM')=='1':signal.signal(signal.SIGTERM,signal.SIG_IGN)
s=socket.socket(socket.AF_UNIX);s.connect(os.environ['GUARD_SOCKET'])
s.sendall((json.dumps({'rank':int(os.environ['LOCAL_RANK']),'token':os.environ['GUARD_TOKEN'],'qsa_mode':os.environ['GUARD_EXPECTED_QSA_MODE']})+'\n').encode())
if s.makefile('rb').readline()!=b'GO\n':raise SystemExit(2)
s.close()
if os.environ.get('FAKE_HOLD')=='1':
 while True:time.sleep(1)
'''


def wait_file(path, proc, seconds=12):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.exists():
            return
        if proc.poll() is not None:
            raise AssertionError(f'process exited {proc.returncode} before {path.name}')
        time.sleep(.02)
    raise AssertionError(f'timed out waiting for {path.name}')


class SignalTraceGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which('cc')
        if not cc:
            raise unittest.SkipTest('C compiler unavailable')
        cls.compiler = cc

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='flash-trace-guard-')
        self.root = Path(self.tmp.name).resolve()
        self.runner = self.root / 'runner'
        self.runner.mkdir()
        shutil.copyfile(GUARD_SOURCE, self.runner / 'runtime_guard.py')
        for name in ('exec_guard.py', 'signal_outer_guard.py'):
            shutil.copyfile(SUPERVISION / name, self.runner / name)
        (self.runner / 'exec_agent.py').write_text(FAKE_AGENT)
        (self.runner / 'fake_middle.py').write_text(FAKE_MIDDLE)
        (self.runner / 'fake_rank.py').write_text(FAKE_RANK)
        self.proxy = self.runner / 'signal_trace_proxy'
        subprocess.run([self.compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
                        str(PROXY_SOURCE), '-o', str(self.proxy)], check=True, timeout=30)
        self.out = self.root / 'out'
        self.out.mkdir()
        (self.out / 'supervisor.ready').touch()
        self.config = self.root / 'config.json'
        self.cfg = {'local_world_size': 2, 'qsa_mode': '1', 'absolute_timeout_seconds': 15,
                    'module': 'fake', 'module_args': [], 'torchrun_args': [],
                    'signal_tracer_sha256': hashlib.sha256(self.proxy.read_bytes()).hexdigest()}
        self.proc = None

    def tearDown(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)
        self.tmp.cleanup()

    def launch(self, trace=True, **extra):
        if not trace:
            self.cfg.pop('signal_tracer_sha256', None)
        self.config.write_text(json.dumps(self.cfg))
        env = dict(os.environ, QWEN_FLASH_QSA_DENSE_IMPLICIT='1',
                   QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1' if trace else '0', **extra)
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'runtime_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return self.proc

    def finish(self, expected=0):
        stdout, stderr = self.proc.communicate(timeout=20)
        self.assertEqual(self.proc.returncode, expected, (stdout, stderr,
                         (self.out / 'train.log').read_text() if (self.out / 'train.log').exists() else ''))
        return json.loads((self.out / 'result.json').read_text())

    def events(self):
        return [json.loads(line) for line in (self.out / 'signal-events.jsonl').read_text().splitlines()]

    def test_disabled_baseline_preserves_original_rank_contract(self):
        self.launch(trace=False)
        result = self.finish()
        self.assertEqual(result['status'], 'CLEAN_EXIT_ECHILD')
        self.assertEqual(sorted(result['registered_ranks']), [0, 1])
        self.assertFalse((self.out / 'signal-events.jsonl').exists())
        self.assertNotIn('tracer', json.loads((self.out / 'ready.json').read_text()))

    def test_enabled_success_pins_real_agent_and_drains(self):
        self.launch()
        result = self.finish()
        self.assertEqual(result['status'], 'CLEAN_EXIT_ECHILD')
        self.assertTrue(result['tree_empty_echild'])
        ready = json.loads((self.out / 'ready.json').read_text())
        events = self.events()
        self.assertNotEqual(ready['agent'], ready['tracer'])
        self.assertEqual(events[0]['target_pid'], ready['agent'])
        self.assertEqual(events[0]['proxy_pid'], ready['tracer'])
        self.assertEqual(events[-1]['type'], 'exit')
        self.assertEqual(events[-1]['exit_code'], 0)

    def test_external_term_records_sender_and_forwards_signal(self):
        self.launch(FAKE_HOLD='1')
        wait_file(self.out / 'ready.json', self.proc)
        target = json.loads((self.out / 'ready.json').read_text())['agent']
        os.kill(target, signal.SIGTERM)
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(result['tree_empty_echild'])
        events = self.events()
        term = [e for e in events if e['type'] == 'signal' and e['signal'] == signal.SIGTERM]
        self.assertEqual(len(term), 1)
        self.assertTrue(term[0]['sender_known'])
        self.assertEqual(term[0]['sender_pid'], os.getpid())
        self.assertEqual(term[0]['sender_uid'], os.getuid())
        self.assertEqual(events[-1]['type'], 'exit')
        self.assertEqual(events[-1]['exit_code'], 128 + signal.SIGTERM)
        self.assertTrue(events[-1]['signaled'])

    def test_sigkill_is_reported_without_inventing_sender(self):
        self.launch(FAKE_HOLD='1')
        wait_file(self.out / 'ready.json', self.proc)
        target = json.loads((self.out / 'ready.json').read_text())['agent']
        fd = os.pidfd_open(target)
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        finally:
            os.close(fd)
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(result['tree_empty_echild'])
        events = self.events()
        self.assertFalse(any(e.get('type') == 'signal' and e.get('signal') == signal.SIGKILL for e in events))
        self.assertEqual(events[-1]['type'], 'exit')
        self.assertEqual(events[-1]['exit_code'], 128 + signal.SIGKILL)
        self.assertTrue(events[-1]['signaled'])

    def test_tracer_death_fails_closed_and_reaps_rank_tree(self):
        self.launch(FAKE_HOLD='1')
        wait_file(self.out / 'ready.json', self.proc)
        ready = json.loads((self.out / 'ready.json').read_text())
        fd = os.pidfd_open(ready['tracer'])
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        finally:
            os.close(fd)
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(result['tree_empty_echild'])

    def test_outer_rejects_incorrect_launcher_identity(self):
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID='99999999')
        result = subprocess.run([sys.executable, str(self.runner / 'signal_outer_guard.py'),
                                 str(self.out), str(self.config)], env=env, capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.out / 'ready.json').exists())

    def test_sigkill_guard_outer_reaps_its_tree(self):
        self.config.write_text(json.dumps(self.cfg))
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()), QWEN_FLASH_QSA_DENSE_IMPLICIT='1',
                   QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1', FAKE_HOLD='1', FAKE_IGNORE_TERM='1')
        lockfd = os.open(self.root / 'gpu.lock', os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'signal_outer_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, pass_fds=(lockfd,))
        os.close(lockfd)
        wait_file(self.out / 'ready.json', self.proc)
        ready = json.loads((self.out / 'ready.json').read_text())
        guard = int(Path(f'/proc/{ready["tracer"]}/stat').read_text().split(') ')[1].split()[1])
        fd = os.pidfd_open(guard)
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        finally:
            os.close(fd)
        time.sleep(.25)
        lockfd = os.open(self.root / 'gpu.lock', os.O_RDWR)
        with self.assertRaises(BlockingIOError):
            fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stdout, stderr = self.proc.communicate(timeout=20)
        fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.close(lockfd)
        self.assertNotEqual(self.proc.returncode, 0, (stdout, stderr))
        outer = json.loads((self.out / 'outer-signal-result.json').read_text())
        self.assertTrue(outer['tree_empty_echild'])
        self.assertEqual(outer['guard_exit'], -signal.SIGKILL)
        self.assertFalse(outer['errors'])
        for pid in (guard, ready['tracer'], ready['agent']):
            self.assertFalse(Path(f'/proc/{pid}').exists(), pid)

    def test_nonleader_thread_signal_can_bypass_provenance(self):
        # This documents a real coverage limit, not successful sender capture.
        libc = ctypes.CDLL(None, use_errno=True)
        if not hasattr(libc, 'tgkill'):
            self.skipTest('libc tgkill unavailable')
        libc.tgkill.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int)
        libc.tgkill.restype = ctypes.c_int
        target_script = self.root / 'multithread_target.py'
        tid_file = self.root / 'nonleader.tid'
        target_script.write_text(
            'import pathlib,signal,sys,threading,time\n'
            'signal.signal(signal.SIGTERM,lambda *_:sys.exit(42))\n'
            'def worker():\n'
            ' pathlib.Path(sys.argv[1]).write_text(str(threading.get_native_id()))\n'
            ' while True:time.sleep(.1)\n'
            'threading.Thread(target=worker,daemon=True).start()\n'
            'while True:time.sleep(.05)\n')
        events_path = self.out / 'direct-events.jsonl'
        log_fd = os.open(events_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        parent, child = socket.socketpair()
        parent.settimeout(10)
        env = dict(os.environ, QWEN_FLASH_SIGNAL_GUARD_PID=str(os.getpid()))
        proc = subprocess.Popen([str(self.proxy), str(child.fileno()), str(log_fd), '--',
                                 sys.executable, str(target_script), str(tid_file)], env=env,
                                pass_fds=(child.fileno(), log_fd), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        child.close(); os.close(log_fd)
        try:
            hello = parent.recv(64)
            self.assertRegex(hello.decode(), r'^PID [1-9][0-9]*\n$')
            target = int(hello[4:-1])
            parent.sendall(b'GO\n'); parent.close()
            wait_file(tid_file, proc)
            tid = int(tid_file.read_text())
            self.assertNotEqual(target, tid)
            self.assertEqual(libc.tgkill(target, tid, signal.SIGTERM), 0, ctypes.get_errno())
            _, stderr = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 42, stderr.decode(errors='replace'))
            events = [json.loads(line) for line in events_path.read_text().splitlines()]
            self.assertEqual(events[-1]['type'], 'exit')
            self.assertEqual(events[-1]['exit_code'], 42)
            self.assertFalse(events[-1]['signaled'])
            self.assertFalse(any(e.get('type') == 'signal' and e.get('signal') == signal.SIGTERM for e in events))
        finally:
            parent.close()
            if proc.poll() is None:
                proc.kill(); proc.wait(timeout=10)

    def test_guard_term_during_stalled_handshake_fails_closed(self):
        self.proxy.unlink()
        self.proxy.write_text('#!/usr/bin/env python3\nimport signal,time\n'
                              'signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT})\n'
                              'time.sleep(30)\n')
        self.proxy.chmod(0o700)
        self.cfg['signal_tracer_sha256'] = hashlib.sha256(self.proxy.read_bytes()).hexdigest()
        self.launch()
        wait_file(self.out / 'signal-events.jsonl', self.proc)
        time.sleep(.1)
        self.proc.terminate()
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(result['tree_empty_echild'])
        self.assertIn('StopRequested', result['failure'])
        self.assertFalse((self.out / 'ready.json').exists())

    def test_non_direct_rank_parent_is_rejected_and_drained(self):
        self.launch(FAKE_BAD_PARENT='1')
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(result['tree_empty_echild'])
        self.assertIn('rank registration rejected', result['failure'])
        self.assertFalse((self.out / 'ready.json').exists())

    def test_configured_tracer_cannot_be_silently_disabled(self):
        self.config.write_text(json.dumps(self.cfg))
        env = dict(os.environ, QWEN_FLASH_QSA_DENSE_IMPLICIT='1', QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='0')
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'runtime_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.proc.communicate(timeout=10)
        self.assertNotEqual(self.proc.returncode, 0)
        self.assertFalse((self.out / 'train.log').exists())
        self.assertFalse((self.out / 'ready.json').exists())

    def test_unpinned_tracer_never_starts_agent(self):
        self.cfg['signal_tracer_sha256'] = '0' * 64
        self.launch()
        self.proc.communicate(timeout=10)
        self.assertNotEqual(self.proc.returncode, 0)
        self.assertFalse((self.out / 'ready.json').exists())
        self.assertFalse((self.out / 'train.log').exists())

    def test_existing_event_log_fails_closed_before_start(self):
        (self.out / 'signal-events.jsonl').write_text('do not overwrite\n')
        self.launch()
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(result['tree_empty_echild'])
        self.assertEqual((self.out / 'signal-events.jsonl').read_text(), 'do not overwrite\n')
        self.assertFalse((self.out / 'ready.json').exists())

    def test_forged_handshake_cannot_claim_unrelated_process(self):
        self.proxy.unlink()
        self.proxy.write_text('#!/usr/bin/env python3\nimport os,signal,socket,sys,time\n'
                              'signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT})\n'
                              's=socket.socket(fileno=int(sys.argv[1]));s.sendall(b"PID 1\\n");time.sleep(30)\n')
        self.proxy.chmod(0o700)
        self.cfg['signal_tracer_sha256'] = hashlib.sha256(self.proxy.read_bytes()).hexdigest()
        self.launch()
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertTrue(result['tree_empty_echild'])
        self.assertIn('parent/state unverifiable', result['failure'])
        self.assertFalse((self.out / 'ready.json').exists())


if __name__ == '__main__':
    unittest.main()
