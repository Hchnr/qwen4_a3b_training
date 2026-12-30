"""CPU-only exclusive-lock and real ptrace contracts for a shell supervisor."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
SUPERVISION = ROOT / 'tools/experimental/diagnostic_supervision'


def wait_path(path, process, timeout=12):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists(): return
        if process.poll() is not None: raise AssertionError(f'process exited {process.returncode} before {path.name}')
        time.sleep(.02)
    raise AssertionError(f'timeout waiting for {path}')


class LauncherSupervisorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = shutil.which('cc')
        if not cls.compiler: raise unittest.SkipTest('C compiler unavailable')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='flash-launcher-supervisor-')
        self.base = Path(self.tmp.name).resolve(); self.locks = self.base / 'locks'; self.locks.mkdir()
        self.proxy = self.base / 'signal_trace_proxy'
        subprocess.run([self.compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
                        str(SUPERVISION / 'signal_trace_proxy.c'), '-o', str(self.proxy)], check=True, timeout=30)
        self.digest = hashlib.sha256(self.proxy.read_bytes()).hexdigest()
        self.runner = self.base / 'runner.py'
        self.runner.write_text('''import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from launcher_signal_supervisor import supervise
if os.environ.get('TEST_STALL_PEER'):
 import ssh_peer_async
 init=ssh_peer_async.PeerSampler.__init__
 def stalled(self,*args,**kwargs):
  kwargs['worker_script']=os.environ['TEST_STALL_PEER'];kwargs['timeout_seconds']=float(os.environ.get('TEST_PEER_TIMEOUT','.1'));kwargs['kill_grace']=.05
  init(self,*args,**kwargs)
 ssh_peer_async.PeerSampler.__init__=stalled
 if os.environ.get('TEST_SUPPRESS_PEER_SIGNALS')=='1':ssh_peer_async.PeerSampler._send_signal=lambda self,sig:None
base=Path(sys.argv[2]); digest=sys.argv[3]
raise SystemExit(supervise(base=base,node=0,proxy=base/'signal_trace_proxy',proxy_sha256=digest,
 command=['bash',str(base/'launch.sh')],lock_root=base/'locks',devices=range(2),expected_parent=os.getppid()))
''')
        self.validate = self.base / 'validate.py'
        self.validate.write_text('''import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from preheld_gpu_locks import verify
verify(Path(sys.argv[2]),range(2),[int(x) for x in os.environ['QWEN_FLASH_SUPERVISOR_LOCK_FDS'].split(',')])
''')
        self.launch = self.base / 'launch.sh'
        self.launch.write_text('''#!/usr/bin/env bash
set -eu
python3 "$TEST_BASE/validate.py" "$TEST_SUPERVISION" "$TEST_BASE/locks"
printf '%s\\n' "$$" > "$TEST_BASE/preflight.pid"
trap 'exit 143' TERM INT HUP
while [ ! -f "$TEST_BASE/go" ]; do sleep .05; done
exec bash "$TEST_BASE/runtime.sh"
''')
        self.runtime = self.base / 'runtime.sh'
        self.runtime.write_text('''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$$" > "$TEST_BASE/runtime.pid"
trap 'exit 143' TERM INT HUP
python3 "$TEST_BASE/orphan.py" &
wait "$!"
''')
        self.orphan = self.base / 'orphan.py'
        self.orphan.write_text('''import os,signal,time
from pathlib import Path
os.setsid()
for s in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):signal.signal(s,signal.SIG_IGN)
Path(os.environ['TEST_BASE']+'/orphan.pid').write_text(str(os.getpid()))
while True:time.sleep(.1)
''')
        self.proc = None
        self.sentinel = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])

    def tearDown(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait(timeout=5)
        if self.sentinel.poll() is None:
            self.sentinel.terminate(); self.sentinel.wait(timeout=5)
        self.tmp.cleanup()

    def start(self, digest=None, peer=False, stall_worker=None, suppress_peer_signals=True, peer_timeout=None):
        env = dict(os.environ, TEST_BASE=str(self.base), TEST_SUPERVISION=str(SUPERVISION), QWEN_FLASH_SSH_PEER_OBSERVE="1" if peer else "0")
        if stall_worker: env['TEST_STALL_PEER'] = str(stall_worker)
        if suppress_peer_signals: env['TEST_SUPPRESS_PEER_SIGNALS']='1'
        if peer_timeout is not None: env['TEST_PEER_TIMEOUT']=str(peer_timeout)
        self.proc = subprocess.Popen([sys.executable, str(self.runner), str(SUPERVISION), str(self.base),
                                      self.digest if digest is None else digest], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return self.proc

    def ready(self, runtime=False):
        wait_path(self.base / 'launcher-trace-ready-node0.json', self.proc)
        wait_path(self.base / 'preflight.pid', self.proc)
        info = json.loads((self.base / 'launcher-trace-ready-node0.json').read_text())
        self.assertEqual(info['shell_pid'], int((self.base / 'preflight.pid').read_text()))
        if runtime:
            (self.base / 'go').touch()
            wait_path(self.base / 'runtime.pid', self.proc); wait_path(self.base / 'orphan.pid', self.proc)
            self.assertEqual(info['shell_pid'], int((self.base / 'runtime.pid').read_text()))
        return info

    def send(self, pid, signum):
        fd = os.pidfd_open(pid)
        try: signal.pidfd_send_signal(fd, signum)
        finally: os.close(fd)

    def assert_locks_held(self):
        for prefix in ('qwen-selective-gpu', 'qwen-expert-retain-gpu'):
            for i in range(2):
                fd = os.open(self.locks / f'{prefix}{i}.lock', os.O_RDWR)
                try:
                    with self.assertRaises(BlockingIOError): fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally: os.close(fd)

    def finish(self, allow_errors=False, expect_locks=True):
        stdout, stderr = self.proc.communicate(timeout=20)
        self.assertNotEqual(self.proc.returncode, 0, (stdout, stderr))
        result = json.loads((self.base / 'launcher-supervisor-result-node0.json').read_text())
        self.assertTrue(result['tree_empty_echild'])
        self.assertEqual(result['locks_retained_until_echild'], expect_locks)
        if not allow_errors: self.assertFalse(result['errors'])
        self.assertIsNone(self.sentinel.poll())
        for prefix in ('qwen-selective-gpu', 'qwen-expert-retain-gpu'):
            for i in range(2):
                fd = os.open(self.locks / f'{prefix}{i}.lock', os.O_CREAT | os.O_RDWR, 0o600)
                try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally: os.close(fd)
        return result

    def test_term_during_preflight_records_direct_sender(self):
        self.start(); info = self.ready(); self.assert_locks_held()
        self.send(info['shell_pid'], signal.SIGTERM); self.finish()
        events = [json.loads(x) for x in (self.base / 'launcher-signal-events-node0.jsonl').read_text().splitlines()]
        term = [x for x in events if x.get('signal') == signal.SIGTERM]
        self.assertEqual(len(term), 1); self.assertEqual(term[0]['sender_pid'], os.getpid())
        self.assertFalse(term[0]['sender_proc_identity_proven'])

    def test_term_after_exec_keeps_locks_while_orphan_drains(self):
        self.start(); info = self.ready(runtime=True); self.send(info['shell_pid'], signal.SIGTERM)
        time.sleep(.25); self.assert_locks_held(); result = self.finish()
        self.assertTrue(result['rescued']); self.assertFalse((Path('/proc') / (self.base / 'orphan.pid').read_text()).exists())

    def test_proxy_sigkill_keeps_locks_while_orphan_drains(self):
        self.start(); info = self.ready(runtime=True); self.send(info['proxy_pid'], signal.SIGKILL)
        time.sleep(.25); self.assert_locks_held(); result = self.finish(); self.assertTrue(result['rescued'])

    def test_shell_sigkill_keeps_locks_while_orphan_drains(self):
        self.start(); info = self.ready(runtime=True); self.send(info['shell_pid'], signal.SIGKILL)
        time.sleep(.25); self.assert_locks_held(); result = self.finish(); self.assertTrue(result['rescued'])

    def test_hup_during_preflight_reaches_shell(self):
        self.start(); info = self.ready(); self.send(info['shell_pid'], signal.SIGHUP); self.finish()
        events = [json.loads(x) for x in (self.base / 'launcher-signal-events-node0.jsonl').read_text().splitlines()]
        hup = [x for x in events if x.get('signal') == signal.SIGHUP]
        self.assertEqual(len(hup), 1); self.assertEqual(hup[0]['sender_pid'], os.getpid())

    def test_supervisor_term_forwards_and_holds_lock_during_drain(self):
        self.start(); self.ready(runtime=True); self.send(self.proc.pid, signal.SIGTERM)
        time.sleep(.25); self.assert_locks_held(); result = self.finish(); self.assertTrue(result['rescued'])
        own = [json.loads(x) for x in (self.base / 'launcher-supervisor-signals-node0.jsonl').read_text().splitlines()]
        term = [x for x in own if x.get('signal') == signal.SIGTERM]
        self.assertEqual(len(term), 1); self.assertEqual(term[0]['sender_pid'], os.getpid())
        self.assertTrue(term[0]['forwarded'])

    def test_optional_peer_observer_supervisor_term(self):
        self.start(peer=True); self.ready(runtime=True); self.send(self.proc.pid, signal.SIGTERM)
        time.sleep(.2); self.assert_locks_held(); self.finish()
        event = [json.loads(x) for x in (self.base / 'launcher-supervisor-signals-node0.jsonl').read_text().splitlines()]
        self.assertEqual(len(event), 1); self.assertTrue(event[0]['forwarded'])
        status = json.loads((self.base / 'peer-snapshot-status-node0.json').read_text())
        self.assertEqual(status['status'], 'unknown'); self.assertTrue(status['worker_reaped'])
        self.assertFalse(status['identity_proven'])

    def test_unreaped_peer_worker_keeps_locks_until_echild(self):
        fake=self.base/'stalled_worker.py'; marker=self.base/'stalled-worker.pid'
        fake.write_text("import os,time\nfrom pathlib import Path\nPath(os.environ.get('UNUSED','"+str(marker)+"')).write_text(str(os.getpid()))\nwhile True:time.sleep(.1)\n")
        self.start(peer=True,stall_worker=fake); self.ready(); wait_path(marker,self.proc)
        self.send(self.proc.pid, signal.SIGTERM); time.sleep(.4)
        self.assertIsNone(self.proc.poll()); self.assert_locks_held()
        status=json.loads((self.base/'peer-snapshot-status-node0.json').read_text())
        self.assertEqual(status['status'],'unknown_pending'); self.assertFalse(status['worker_reaped'])
        self.send(int(marker.read_text()),signal.SIGKILL); self.finish()
        status=json.loads((self.base/'peer-snapshot-status-node0.json').read_text())
        self.assertEqual(status['status'],'unknown'); self.assertTrue(status['worker_reaped'])

    def test_failed_peer_request_keeps_lock_and_records_manager_term(self):
        fake=self.base/'closed_worker.py';marker=self.base/'closed-worker.pid'
        fake.write_text("import os,time,socket,sys,signal\nfrom pathlib import Path\n"
                        "signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM})\n"
                        "socket.socket(fileno=int(sys.argv[1])).close()\n"
                        "Path('"+str(marker)+"').write_text(str(os.getpid()))\nwhile True:time.sleep(.1)\n")
        self.start(peer=True,stall_worker=fake,suppress_peer_signals=False,peer_timeout=.6)
        self.ready(); wait_path(marker,self.proc)
        self.send(self.proc.pid,signal.SIGTERM);time.sleep(.15)
        self.assertIsNone(self.proc.poll());self.assert_locks_held()
        self.finish()
        status=json.loads((self.base/'peer-snapshot-status-node0.json').read_text())
        self.assertEqual(status['status'],'unknown');self.assertEqual(status['request_submit_outcome'],'request_unavailable')
        self.assertEqual(status['manager_signals'][0]['signal'],signal.SIGTERM)
        self.assertGreaterEqual(status['manager_signals'][0]['mono_ns']-status['request_submitted_mono_ns'],500_000_000)
        self.assertEqual(status['worker_exit_signal'],signal.SIGTERM)

    def test_hung_sender_probe_keeps_supervisor_locks_until_echild(self):
        marker=self.base/'probe-helper.pid';worker_marker=self.base/'probe-worker.pid'
        helper=self.base/'hung_probe.py'
        helper.write_text("import os,signal,time\nfrom pathlib import Path\n"
                          "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
                          "signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM})\n"
                          "Path('"+str(marker)+"').write_text(str(os.getpid()))\nwhile True:time.sleep(.1)\n")
        wrapper=self.base/'worker_wrapper.py'
        wrapper.write_text("import os,sys,socket,subprocess\nfrom pathlib import Path\n"
                           "sys.path.insert(0,'"+str(SUPERVISION)+"')\nimport ssh_peer_worker as worker\n"
                           "def hung_probe():\n"
                           " a,b=socket.socketpair();a.setblocking(False)\n"
                           " worker.PROBE_SOCKET=a\n"
                           " worker.PROBE_CHILD=subprocess.Popen([sys.executable,'"+str(helper)+"'],pass_fds=(b.fileno(),),"
                           "start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env={})\n"
                           " b.close()\n"
                           "worker.start_probe=hung_probe\n"
                           "Path('"+str(worker_marker)+"').write_text(str(os.getpid()))\nworker.main()\n")
        self.start(peer=True,stall_worker=wrapper,suppress_peer_signals=False,peer_timeout=1)
        self.ready();wait_path(marker,self.proc);wait_path(worker_marker,self.proc)
        self.send(int(worker_marker.read_text()),signal.SIGTERM);time.sleep(.15)
        self.send(self.proc.pid,signal.SIGTERM)
        time.sleep(.4);self.assertIsNone(self.proc.poll());self.assert_locks_held()
        result=self.finish();self.assertTrue(result['rescued']);self.assertTrue(result['tree_empty_echild'])
        status=json.loads((self.base/'peer-snapshot-status-node0.json').read_text())
        self.assertTrue(status['worker_reaped']);self.assertEqual(status['worker_exit_signal'],signal.SIGTERM)
        rows=[json.loads(x) for x in (self.base/'peer-worker-events-node0.jsonl').read_text().splitlines()]
        self.assertTrue(any(x.get('reason')=='probe_timeout' for x in rows))

    def test_optional_peer_observer_shell_term(self):
        self.start(peer=True); info=self.ready(); self.send(info['shell_pid'], signal.SIGTERM); self.finish()
        status = json.loads((self.base / 'peer-snapshot-status-node0.json').read_text())
        self.assertEqual(status['status'], 'unknown'); self.assertTrue(status['worker_reaped'])
        self.assertEqual(status.get('source_layer'), 'shell')

    def test_prehandshake_proxy_failure_does_not_start_shell(self):
        self.proxy.write_text('#!/bin/sh\nexit 0\n'); self.proxy.chmod(0o700)
        self.digest = hashlib.sha256(self.proxy.read_bytes()).hexdigest()
        self.start(); result = self.finish(allow_errors=True)
        self.assertIn('launch:RuntimeError', result['errors'])
        self.assertFalse((self.base / 'preflight.pid').exists())

    def test_invalid_proxy_digest_fails_without_shell(self):
        self.start(digest='0' * 64); result = self.finish(allow_errors=True, expect_locks=False)
        self.assertIn('launch:ValueError', result['errors'])
        self.assertIsNone(result['shell_pid']); self.assertFalse((self.base / 'preflight.pid').exists())


if __name__ == '__main__':
    unittest.main()
