"""CPU contracts for nested subreapers and the complete outer lock set."""
import fcntl
import hashlib
import importlib.util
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
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT/'tests/experimental/launcher_signal_contract'
SUP = ROOT/'tools/experimental/diagnostic_supervision'
spec = importlib.util.spec_from_file_location('world16_extra_locks', EXPERIMENT/'world16_extra_locks.py')
locks = importlib.util.module_from_spec(spec); spec.loader.exec_module(locks)


def wait_for(path, proc, timeout=15):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if path.exists(): return
        if proc.poll() is not None: raise AssertionError(f'exited {proc.returncode} before {path}')
        time.sleep(.025)
    raise AssertionError(f'timeout waiting for {path}')


class OuterLocksTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='world16-outer-')
        self.base=Path(self.tmp.name);self.lockroot=self.base/'locks';self.lockroot.mkdir()
        self.out=self.base/'out';self.out.mkdir();self.inner=self.base/'inner';self.inner.mkdir()
        self.outsrc=self.base/'outer';self.outsrc.mkdir()
        for src,dst in [('world16_extra_locks.py','preheld_gpu_locks.py'),
                        ('world16_outer_supervisor.py','launcher_signal_supervisor.py'),
                        ('world16_inner_release_gate.py','world16_inner_release_gate.py')]:
            shutil.copyfile(EXPERIMENT/src,self.outsrc/dst)
        shutil.copyfile(SUP/'outer_signal_observer.py',self.outsrc/'outer_signal_observer.py')
        self.proxy=self.base/'proxy'
        subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2',str(SUP/'signal_trace_proxy.c'),'-o',str(self.proxy)],check=True,timeout=30)
        self.digest=hashlib.sha256(self.proxy.read_bytes()).hexdigest()
        self.process=None

    def tearDown(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=5)
        self.tmp.cleanup()

    def test_production_namespace_and_overlap(self):
        p=locks.paths(self.lockroot,range(8));self.assertEqual(len(p),41);self.assertEqual(len(set(p)),41)
        self.assertFalse(any('selective' in str(x) or 'expert-retain' in str(x) for x in p))
        self.assertEqual(len(locks.paths(self.lockroot,(2,3))),10)
        self.assertTrue(any('gpu7' in str(x) and 'b759' in str(x) for x in p))

    def test_conflict_rolls_back_previous_locks(self):
        paths=locks.paths(self.lockroot,range(8)); victim=paths[-1]
        fd=os.open(victim,os.O_CREAT|os.O_RDWR,0o600);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            with self.assertRaises(BlockingIOError):locks.acquire(self.lockroot,range(8))
            for path in paths[:-1]:
                probe=os.open(path,os.O_RDWR);fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB);os.close(probe)
        finally:os.close(fd)

    def test_locked_exec_checks_locks_before_rejecting_busy_gpu(self):
        with mock.patch.object(sys, 'path', [str(EXPERIMENT)]+sys.path):
            spec=importlib.util.spec_from_file_location('world16_locked_exec', EXPERIMENT/'world16_locked_exec.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        args=['locked_exec','/tmp/bundle','0'*64,'/tmp/flash-ga4-omp16-c90104','0',
              '/tmp/flash-ga4-omp16-c90104-extra-node0']
        rows='\n'.join(f'{i}, {5 if i==3 else 0}, 0' for i in range(8))
        with mock.patch.object(sys,'argv',args), mock.patch.object(module,'verify_bundle'), \
             mock.patch.object(module,'verify_locks') as v, \
             mock.patch.object(module.subprocess,'check_output',return_value=rows) as q, \
             mock.patch.object(module.os,'execv') as execute:
            with self.assertRaisesRegex(RuntimeError,'GPU resources busy'):module.main()
        v.assert_called_once();q.assert_called_once();execute.assert_not_called()

    def test_locked_exec_rejects_busy_rendezvous_port(self):
        with mock.patch.object(sys, 'path', [str(EXPERIMENT)]+sys.path):
            spec=importlib.util.spec_from_file_location('world16_locked_exec', EXPERIMENT/'world16_locked_exec.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        args=['locked_exec','/tmp/bundle','0'*64,'/tmp/flash-ga4-omp16-c90104','0',
              '/tmp/flash-ga4-omp16-c90104-extra-node0']
        rows='\n'.join(f'{i}, 0, 0' for i in range(8))
        busy=mock.MagicMock();busy.__enter__.return_value.bind.side_effect=OSError('port busy')
        with mock.patch.object(sys,'argv',args), mock.patch.object(module,'verify_bundle'), \
             mock.patch.object(module,'verify_locks'), \
             mock.patch.object(module.subprocess,'check_output',side_effect=[rows,'']), \
             mock.patch.object(module,'launcher_rendezvous_port',return_value=39961), \
             mock.patch.object(module.socket,'socket',return_value=busy), mock.patch.object(module.os,'execv') as execute:
            with self.assertRaisesRegex(OSError,'port busy'):module.main()
        execute.assert_not_called()

    def test_port_derived_from_integrity_checked_launcher_and_rank_barrier_conflict(self):
        with mock.patch.object(sys, 'path', [str(EXPERIMENT)]+sys.path):
            spec=importlib.util.spec_from_file_location('world16_port_test', EXPERIMENT/'world16_locked_exec.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        text='exec bash "$run/train_node.sh" "$run" "$node" diagnostic 39961 "$checkpoint"\n'
        launcher=self.base/'start-node.sh';launcher.write_text(text)
        (self.base/'outer-files.sha256').write_text(hashlib.sha256(text.encode()).hexdigest()+'  start-node.sh\n')
        self.assertEqual(module.launcher_rendezvous_port(self.base),39961)
        launcher.write_text(text.replace('39961','39962'))
        with self.assertRaisesRegex(ValueError,'digest differs'):module.launcher_rendezvous_port(self.base)
        rows='\n'.join(f'{i}, 0, 0' for i in range(8))
        args=['locked_exec','/tmp/bundle','0'*64,'/tmp/flash-ga4-omp16-c90104','0',
              '/tmp/flash-ga4-omp16-c90104-extra-node0']
        seen=[]
        class Socket:
            def __init__(self,*args):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def bind(self, address):
                seen.append(address[1])
                if address[1]==39966:raise OSError('rank barrier port busy')
        with mock.patch.object(sys,'argv',args), mock.patch.object(module,'verify_bundle'), \
             mock.patch.object(module,'verify_locks'), \
             mock.patch.object(module.subprocess,'check_output',side_effect=[rows,'']), \
             mock.patch.object(module,'launcher_rendezvous_port',return_value=39961), \
             mock.patch.object(module.socket,'socket',side_effect=Socket), mock.patch.object(module.os,'execv') as execute:
            with self.assertRaisesRegex(OSError,'rank barrier port busy'):module.main()
        self.assertEqual(seen,list(range(39961,39967)));execute.assert_not_called()

    def test_nested_inner_kill_reaps_detached_descendant_before_outer_unlock(self):
        orphan=self.base/'orphan.py';orphan.write_text("import os,signal,time\nfrom pathlib import Path\nos.setsid()\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\nPath(os.environ['ORPHAN_PID']).write_text(str(os.getpid()))\nwhile True:time.sleep(.1)\n")
        shell=self.base/'inner.sh';shell.write_text('exec python3 "$ORPHAN_SCRIPT"\n')
        # A shell starts an independently sessioned child then remains the inner traced leader.
        shell.write_text('python3 "$ORPHAN_SCRIPT" &\nwait "$!"\n')
        inner_runner=self.base/'inner_runner.py';inner_runner.write_text('''import os,sys,json\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nfrom launcher_signal_supervisor import supervise\nbase=Path(sys.argv[2]); marker=Path(sys.argv[3]); marker.write_text(json.dumps({'pid':os.getpid(),'node':0}))\nraise SystemExit(supervise(base=base,node=0,proxy=Path(sys.argv[4]),proxy_sha256=sys.argv[5],command=['bash',sys.argv[6]],lock_root=Path(sys.argv[7]),devices=(2,3),expected_parent=os.getppid()))\n''')
        outer_runner=self.base/'outer_runner.py';outer_runner.write_text('''import os,sys\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nfrom launcher_signal_supervisor import supervise\nbase=Path(sys.argv[2]);proxy=Path(sys.argv[4])\ncmd=[sys.executable,sys.argv[6],sys.argv[7],sys.argv[8],str(base/'inner-intent.json'),str(proxy),sys.argv[5],sys.argv[9],sys.argv[3]]\nraise SystemExit(supervise(base=base,node=0,proxy=proxy,proxy_sha256=sys.argv[5],command=cmd,lock_root=Path(sys.argv[3]),devices=(2,3),expected_parent=os.getppid()))\n''')
        env=dict(os.environ,ORPHAN_SCRIPT=str(orphan),ORPHAN_PID=str(self.base/'orphan.pid'),QWEN_FLASH_SSH_PEER_OBSERVE='0')
        args=[sys.executable,str(outer_runner),str(self.outsrc),str(self.out),str(self.lockroot),str(self.proxy),self.digest,str(inner_runner),str(SUP),str(self.inner),str(shell)]
        self.process=subprocess.Popen(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        wait_for(self.base/'orphan.pid',self.process);wait_for(self.inner/'launcher-trace-ready-node0.json',self.process)
        inner_info=json.loads((self.inner/'launcher-trace-ready-node0.json').read_text())
        allpaths=locks.paths(self.lockroot,(2,3))+[self.lockroot/f'{p}{i}.lock' for p in ('qwen-selective-gpu','qwen-expert-retain-gpu') for i in (2,3)]
        for path in allpaths:
            fd=os.open(path,os.O_RDWR)
            try:
                with self.assertRaises(BlockingIOError):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            finally:os.close(fd)
        os.kill(inner_info['supervisor_pid'],signal.SIGKILL)
        time.sleep(.4);self.assertIsNone(self.process.poll())
        for path in locks.paths(self.lockroot,(2,3)):
            fd=os.open(path,os.O_RDWR)
            try:
                with self.assertRaises(BlockingIOError):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            finally:os.close(fd)
        stdout,stderr=self.process.communicate(timeout=20)
        self.assertNotEqual(self.process.returncode,0,(stdout,stderr))
        result=json.loads((self.out/'launcher-supervisor-result-node0.json').read_text())
        self.assertTrue(result['tree_empty_echild']);self.assertTrue(result['locks_retained_until_echild'])
        self.assertEqual(result['inner_supervisor_echild'],'UNKNOWN')
        self.assertFalse(Path('/proc', (self.base/'orphan.pid').read_text()).exists())
        for path in allpaths:
            fd=os.open(path,os.O_RDWR);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);os.close(fd)


if __name__=='__main__':unittest.main()
