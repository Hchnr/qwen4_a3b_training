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
from unittest.mock import patch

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
precast=os.environ['GUARD_EXPECTED_QSA_PRECAST_MODE']
if os.environ.get('FAKE_BAD_PRECAST_RANK')==os.environ['LOCAL_RANK']:precast='1' if precast=='0' else '0'
s.sendall((json.dumps({'rank':int(os.environ['LOCAL_RANK']),'token':os.environ['GUARD_TOKEN'],'qsa_mode':os.environ['GUARD_EXPECTED_QSA_MODE'],'qsa_precast_mode':precast})+'\n').encode())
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
        self.env_patch = patch.dict(os.environ, {'QWEN_FLASH_QSA_PRECAST_TEACHER': '0'})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.tmp = tempfile.TemporaryDirectory(prefix='flash-trace-guard-')
        self.root = Path(self.tmp.name).resolve()
        self.runner = self.root / 'runner'
        self.runner.mkdir()
        shutil.copyfile(GUARD_SOURCE, self.runner / 'runtime_guard.py')
        for name in ('exec_guard.py', 'signal_outer_guard.py', 'signal_wait_outer_guard.py', 'outer_signal_observer.py', 'precast_mode.py'):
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
        self.cfg = {'local_world_size': 2, 'qsa_mode': '1', 'qsa_precast_mode': '0', 'absolute_timeout_seconds': 15,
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

    def test_mismatched_rank_precast_refused_before_ready(self):
        self.launch(trace=False, FAKE_BAD_PRECAST_RANK='1')
        result = self.finish(expected=1)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertIn('rank registration rejected', result['failure'])
        self.assertFalse((self.out / 'ranks-ready.json').exists())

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
        self.assertEqual(term[0]['sender_proc_status'], 'ok')
        self.assertEqual(term[0]['sender_ppid'], os.getppid())
        self.assertGreater(term[0]['sender_starttime_ticks'], 0)
        self.assertIn(term[0]['sender_state'], 'RSDZTWtXxKWPIN')
        self.assertEqual(term[0]['sender_pid_ns_status'], 'ok')
        self.assertTrue(term[0]['sender_ns_matches_tracer'])
        self.assertFalse(term[0]['sender_proc_identity_proven'])
        self.assertEqual(events[-1]['type'], 'exit')
        self.assertEqual(events[-1]['exit_code'], 128 + signal.SIGTERM)
        self.assertTrue(events[-1]['signaled'])

    def test_sender_ancestry_and_cmdline_hash_without_plaintext(self):
        self.launch(FAKE_HOLD='1')
        wait_file(self.out / 'ready.json', self.proc)
        target = json.loads((self.out / 'ready.json').read_text())['agent']
        sentinel = 'dummy_secret_DO_NOT_LOG_9135'
        program = ('import os,signal,sys,time; print("READY",flush=True); '
                   'sys.stdin.read(1); os.kill(int(sys.argv[1]),signal.SIGTERM); time.sleep(30)')
        sender = subprocess.Popen([sys.executable, '-c', program, str(target), sentinel],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.assertEqual(sender.stdout.readline(), b'READY\n')
            expected = hashlib.sha256(Path(f'/proc/{sender.pid}/cmdline').read_bytes()).hexdigest()
            sender.stdin.write(b'G'); sender.stdin.flush()
            self.finish(expected=1)
            raw = (self.out / 'signal-events.jsonl').read_text()
            self.assertNotIn(sentinel, raw)
            events = [e for e in map(json.loads, raw.splitlines())
                      if e.get('type') == 'signal' and e.get('signal') == signal.SIGTERM]
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual(event['sender_pid'], sender.pid)
            self.assertEqual(event['sender_cmdline_sha256_status'], 'ok')
            self.assertEqual(event['sender_cmdline_sha256'], expected)
            self.assertEqual(event['sender_parent']['pid'], os.getpid())
            self.assertEqual(event['sender_parent']['proc_status'], 'ok')
            self.assertGreater(event['sender_parent']['starttime_ticks'], 0)
            self.assertEqual(event['sender_grandparent']['pid'], os.getppid())
            self.assertIn(event['sender_grandparent']['proc_status'], ('ok', 'gone', 'permission', 'unknown'))
            self.assertFalse(event['sender_proc_identity_proven'])
        finally:
            if sender.poll() is None:
                sender.terminate(); sender.wait(timeout=10)
            for stream in (sender.stdin, sender.stdout, sender.stderr):
                if stream is not None: stream.close()

    def test_fast_sender_is_not_promoted_to_verified_identity(self):
        self.launch(FAKE_HOLD='1')
        wait_file(self.out / 'ready.json', self.proc)
        target = json.loads((self.out / 'ready.json').read_text())['agent']
        sender = subprocess.Popen([sys.executable, '-c',
            'import os,signal,sys; os.kill(int(sys.argv[1]),signal.SIGTERM)', str(target)])
        self.assertEqual(sender.wait(timeout=10), 0)
        self.finish(expected=1)
        events = [e for e in self.events() if e.get('type') == 'signal' and e.get('signal') == signal.SIGTERM]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['sender_pid'], sender.pid)
        self.assertIn(events[0]['sender_proc_status'], ('ok', 'gone', 'changed', 'permission', 'unknown'))
        self.assertFalse(events[0]['sender_proc_identity_proven'])

    def test_sender_proc_reuse_gone_and_namespace_fixtures(self):
        # Compile-time fixture hook changes the fake stat after its first read;
        # production builds contain no hook or configurable proc root.
        root = self.root / 'fake-proc'; sender = root / '42'; (sender / 'ns').mkdir(parents=True)
        (root / 'self' / 'ns').mkdir(parents=True)
        (sender / 'comm').write_text('shortsender\n')
        (sender / 'ns' / 'pid').symlink_to('pid:[222]')
        (root / 'self' / 'ns' / 'pid').symlink_to('pid:[111]')
        stat = '42 (shortsender) S 7 8 ' + ('0 ' * 16) + '12345 0\n'
        (sender / 'stat').write_text(stat)
        (sender / 'cmdline').write_bytes(b'dummy_secret_fixture\x00arg\x00')
        for pid, ppid, start in ((7, 8, 707), (8, 1, 808)):
            parent = root / str(pid); (parent / 'ns').mkdir(parents=True)
            (parent / 'comm').write_text(f'parent{pid}\n')
            (parent / 'ns' / 'pid').symlink_to('pid:[222]')
            (parent / 'stat').write_text(f'{pid} (parent{pid}) S {ppid} 8 ' + ('0 ' * 16) + f'{start} 0\n')
        harness = self.root / 'proc_fixture.c'
        harness.write_text(r"""#define SIGNAL_TRACE_TESTING
#define main proxy_original_main
#include """ + json.dumps(str(PROXY_SOURCE)) + r"""
#undef main
static const char *fixture_root, *action;
void signal_trace_test_after_first_stat(pid_t pid) {
 char path[4096]; snprintf(path,sizeof(path),"%s/%ld/stat",fixture_root,(long)pid);
 if (!strcmp(action,"gone")) { unlink(path); return; }
 if (!strcmp(action,"reuse") || (!strcmp(action,"parentreuse") && pid==7)) {
  FILE *f=fopen(path,"w"); if (!f) _exit(120);
  fprintf(f,"42 (newprocess) S 7 8 ");
  for (int i=0;i<16;i++) fprintf(f,"0 ");
  fprintf(f,"54321 0\n"); fclose(f);
 }
}
int main(int argc,char **argv) {
 if (argc!=3) return 2;
 fixture_root=argv[1]; action=argv[2];
 if (!strcmp(action,"permission")) { puts(proc_error(EACCES)); return 0; }
 if (!strcmp(action,"hash")) {
  char digest[65]={0}; const char *status=cmdline_sha256(fixture_root,42,digest);
  printf("%s %s\n",status,digest); return 0;
 }
 struct sender_snapshot s=sender_snapshot(fixture_root,42);
 if (!strcmp(action,"parentreuse")) {
  struct term_context c=capture_term_context(fixture_root,42,&s);
  printf("%s %s %s\n",s.status,c.parent.status,c.grandparent.status); return 0;
 }
 printf("%s %s %d %llu\n",s.status,s.ns_status,(int)s.ns_match,s.stat.starttime); return 0;
}
""")
        binary = self.root / 'proc_fixture'
        subprocess.run([self.compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2', str(harness), '-o', str(binary)], check=True, timeout=30)
        def run(mode):
            return subprocess.check_output([str(binary), str(root), mode], text=True, timeout=5).strip()
        self.assertEqual(run('normal'), 'ok ok 0 12345')  # distinct PID namespaces
        expected = hashlib.sha256((sender / 'cmdline').read_bytes()).hexdigest()
        self.assertEqual(run('hash'), 'ok ' + expected)
        self.assertNotIn('dummy_secret_fixture', run('hash'))
        self.assertEqual(run('parentreuse'), 'ok changed unverified')
        self.assertEqual(run('reuse').split()[0], 'changed')
        (sender / 'stat').write_text(stat)
        self.assertEqual(run('gone').split()[0], 'gone')
        self.assertEqual(run('permission'), 'permission')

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
        for name in ('signal_outer_guard.py', 'signal_wait_outer_guard.py'):
            result = subprocess.run([sys.executable, str(self.runner / name),
                                     str(self.out), str(self.config)], env=env, capture_output=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((self.out / 'ready.json').exists())

    def _sigkill_guard_outer_reaps_its_tree(self, name):
        self.config.write_text(json.dumps(self.cfg))
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()), QWEN_FLASH_QSA_DENSE_IMPLICIT='1',
                   QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1', FAKE_HOLD='1', FAKE_IGNORE_TERM='1')
        lockfd = os.open(self.root / 'gpu.lock', os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.proc = subprocess.Popen([sys.executable, str(self.runner / name),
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

    def test_sigkill_guard_outer_reaps_its_tree(self):
        self._sigkill_guard_outer_reaps_its_tree('signal_outer_guard.py')

    def test_sigkill_guard_sigwait_outer_retains_lock_until_reaped(self):
        self._sigkill_guard_outer_reaps_its_tree('signal_wait_outer_guard.py')

    def _outer_sigwait_case(self, signum):
        self.config.write_text(json.dumps(self.cfg))
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()),
                   QWEN_FLASH_QSA_DENSE_IMPLICIT='1', QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1', FAKE_HOLD='1')
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'signal_wait_outer_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        wait_file(self.out / 'ready.json', self.proc)
        fd = os.pidfd_open(self.proc.pid)
        try:
            signal.pidfd_send_signal(fd, signum)
        finally:
            os.close(fd)
        stdout, stderr = self.proc.communicate(timeout=20)
        self.assertNotEqual(self.proc.returncode, 0, (stdout, stderr))
        inner = json.loads((self.out / 'result.json').read_text())
        outer = json.loads((self.out / 'outer-signal-result.json').read_text())
        self.assertEqual(inner['status'], 'INCOMPLETE')
        self.assertTrue(inner['tree_empty_echild'])
        self.assertIn(f'signal {int(signum)}', inner['failure'])
        self.assertTrue(outer['tree_empty_echild'])
        self.assertIn(int(signum), outer['signals_seen'])
        self.assertFalse(outer['outer_signal_coverage_complete'])
        self.assertFalse(outer['errors'])
        events = [json.loads(x) for x in (self.out / 'outer-signal-events.jsonl').read_text().splitlines()]
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event['sender_pid'], os.getpid())
        self.assertEqual(event['signal'], int(signum))
        self.assertTrue(event['forwarded'])
        if signum == signal.SIGTERM:
            self.assertEqual(event['sender']['proc_status'], 'ok')
            self.assertFalse(event['sender']['identity_proven'])
            self.assertEqual(event['cmdline_sha256_status'], 'ok')
            self.assertEqual(event['cmdline_sha256'], hashlib.sha256(Path('/proc/self/cmdline').read_bytes()).hexdigest())
        else:
            self.assertEqual(event['capture_status'], 'not_requested')

    def test_outer_sigwait_sender_ancestry_hash_never_logs_plaintext(self):
        self.config.write_text(json.dumps(self.cfg))
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()),
                   QWEN_FLASH_QSA_DENSE_IMPLICIT='1', QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1', FAKE_HOLD='1')
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'signal_wait_outer_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        wait_file(self.out / 'ready.json', self.proc)
        sentinel = 'dummy_outer_secret_DO_NOT_LOG_2718'
        program = ('import os,signal,sys,time; print("READY",flush=True); '
                   'sys.stdin.read(1); os.kill(int(sys.argv[1]),signal.SIGTERM); time.sleep(30)')
        sender = subprocess.Popen([sys.executable, '-c', program, str(self.proc.pid), sentinel],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.assertEqual(sender.stdout.readline(), b'READY\n')
            digest = hashlib.sha256(Path(f'/proc/{sender.pid}/cmdline').read_bytes()).hexdigest()
            sender.stdin.write(b'G'); sender.stdin.flush()
            self.proc.communicate(timeout=20)
            self.assertNotEqual(self.proc.returncode, 0)
            raw = (self.out / 'outer-signal-events.jsonl').read_text()
            self.assertNotIn(sentinel, raw)
            event = json.loads(raw)
            self.assertEqual(event['sender_pid'], sender.pid)
            self.assertEqual(event['cmdline_sha256_status'], 'ok')
            self.assertEqual(event['cmdline_sha256'], digest)
            self.assertEqual(event['parent']['pid'], os.getpid())
            self.assertEqual(event['parent']['proc_status'], 'ok')
            self.assertEqual(event['grandparent']['pid'], os.getppid())
            self.assertTrue(event['forwarded'])
            self.assertTrue(json.loads((self.out / 'outer-signal-result.json').read_text())['tree_empty_echild'])
        finally:
            if sender.poll() is None:
                sender.terminate(); sender.wait(timeout=10)
            for stream in (sender.stdin, sender.stdout, sender.stderr):
                if stream is not None: stream.close()

    def test_outer_sigwait_forwards_before_slow_metadata_capture(self):
        self.config.write_text(json.dumps(self.cfg))
        marker = self.root / 'capture-started'
        (self.runner / 'outer_signal_observer.py').write_text(
            'import pathlib,time\n'
            'def capture(info):\n'
            f' pathlib.Path({str(marker)!r}).write_text("started")\n'
            ' time.sleep(4)\n'
            ' return {"type":"signal","signal":info.si_signo}\n')
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()),
                   QWEN_FLASH_QSA_DENSE_IMPLICIT='1', QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1', FAKE_HOLD='1')
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'signal_wait_outer_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        wait_file(self.out / 'ready.json', self.proc)
        self.proc.send_signal(signal.SIGTERM)
        wait_file(marker, self.proc)
        # The guard must finish while the outer remains in the slow capture.
        wait_file(self.out / 'result.json', self.proc, seconds=3)
        inner = json.loads((self.out / 'result.json').read_text())
        self.assertEqual(inner['status'], 'INCOMPLETE')
        self.assertTrue(inner['tree_empty_echild'])
        self.proc.communicate(timeout=15)
        self.assertNotEqual(self.proc.returncode, 0)
        event = json.loads((self.out / 'outer-signal-events.jsonl').read_text())
        self.assertTrue(event['forwarded'])

    def test_outer_sigwait_signal_during_guard_spawn(self):
        self.config.write_text(json.dumps(self.cfg))
        marker = self.root / 'exec-guard-started'
        (self.runner / 'exec_guard.py').write_text(
            'import pathlib,signal,sys,time\n'
            'signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))\n'
            'signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})\n'
            f'pathlib.Path({str(marker)!r}).write_text("ready")\n'
            'while True:time.sleep(.1)\n')
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()),
                   QWEN_FLASH_QSA_DENSE_IMPLICIT='1', QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1')
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'signal_wait_outer_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        wait_file(marker, self.proc)
        self.proc.send_signal(signal.SIGTERM)
        self.proc.communicate(timeout=20)
        self.assertNotEqual(self.proc.returncode, 0)
        self.assertFalse((self.out / 'ready.json').exists())
        result = json.loads((self.out / 'outer-signal-result.json').read_text())
        self.assertTrue(result['tree_empty_echild'])
        self.assertIn(signal.SIGTERM, result['signals_seen'])
        event = json.loads((self.out / 'outer-signal-events.jsonl').read_text())
        self.assertTrue(event['forwarded'])

    def test_outer_sigwait_refuses_existing_event_file_before_spawn(self):
        (self.out / 'outer-signal-events.jsonl').write_text('existing\n')
        self.config.write_text(json.dumps(self.cfg))
        env = dict(os.environ, QWEN_FLASH_EXPECTED_LAUNCHER_PID=str(os.getpid()),
                   QWEN_FLASH_QSA_DENSE_IMPLICIT='1', QWEN_FLASH_TRACE_TORCHRUN_SIGNALS='1')
        self.proc = subprocess.Popen([sys.executable, str(self.runner / 'signal_wait_outer_guard.py'),
                                      str(self.out), str(self.config)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.proc.communicate(timeout=10)
        self.assertNotEqual(self.proc.returncode, 0)
        self.assertFalse((self.out / 'ready.json').exists())

    def test_outer_sigwait_captures_and_forwards_term(self):
        self._outer_sigwait_case(signal.SIGTERM)

    def test_outer_sigwait_forwards_hup_without_losing_cleanup(self):
        self._outer_sigwait_case(signal.SIGHUP)

    def test_outer_sigwait_forwards_int_without_losing_cleanup(self):
        self._outer_sigwait_case(signal.SIGINT)

    def test_proxy_forwards_before_slow_sender_snapshot(self):
        hook = self.root / 'slow_hook.c'
        hook.write_text(r"""#include <fcntl.h>
#include <stdlib.h>
#include <sys/types.h>
#include <unistd.h>
void signal_trace_test_after_first_stat(pid_t pid) {
 (void)pid; static int once=0; if (once++) return;
 const char *p=getenv("TEST_SLOW_MARKER"); if (!p) _exit(121);
 int fd=open(p,O_WRONLY|O_CREAT|O_EXCL,0600); if(fd<0) _exit(122);
 if(write(fd,"1",1)!=1) _exit(123);
 close(fd); sleep(4);
}
""")
        slow_proxy = self.root / 'slow-proxy'
        subprocess.run([self.compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
                        '-DSIGNAL_TRACE_TESTING', str(PROXY_SOURCE), str(hook), '-o', str(slow_proxy)],
                       check=True, timeout=30)
        target_script = self.root / 'signal_target.py'
        ready_file = self.root / 'target.ready'; received = self.root / 'target.received'
        target_script.write_text(
            'import pathlib,signal,sys,time\n'
            'def stop(*_):\n'
            ' pathlib.Path(sys.argv[2]).write_text("received"); sys.exit(42)\n'
            'signal.signal(signal.SIGTERM,stop)\n'
            'pathlib.Path(sys.argv[1]).write_text("ready")\n'
            'while True:time.sleep(.05)\n')
        events_path = self.out / 'slow-events.jsonl'; hook_marker = self.root / 'hook.started'
        log_fd = os.open(events_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        parent, child = socket.socketpair(); parent.settimeout(10)
        env = dict(os.environ, QWEN_FLASH_SIGNAL_GUARD_PID=str(os.getpid()), TEST_SLOW_MARKER=str(hook_marker))
        proc = subprocess.Popen([str(slow_proxy), str(child.fileno()), str(log_fd), '--',
                                 sys.executable, str(target_script), str(ready_file), str(received)],
                                env=env, pass_fds=(child.fileno(), log_fd), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        child.close(); os.close(log_fd)
        try:
            hello = parent.recv(64); self.assertRegex(hello.decode(), r'^PID [1-9][0-9]*\n$')
            target = int(hello[4:-1]); parent.sendall(b'GO\n'); parent.close()
            wait_file(ready_file, proc); os.kill(target, signal.SIGTERM)
            wait_file(hook_marker, proc); wait_file(received, proc, seconds=2)
            _, stderr = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 42, stderr.decode(errors='replace'))
            events = [json.loads(line) for line in events_path.read_text().splitlines()]
            self.assertTrue(any(e.get('type') == 'signal' and e.get('signal') == signal.SIGTERM for e in events))
        finally:
            parent.close()
            if proc.poll() is None:
                proc.kill(); proc.wait(timeout=10)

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
