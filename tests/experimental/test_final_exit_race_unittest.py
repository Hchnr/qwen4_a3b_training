"""CPU-only regression tests for final exit / monitor failure ordering."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/experimental/diagnostic_supervision'))
from final_grace import read_marker
from local_supervisor import check_finished_evidence, proc_identity

RUN = '1234567890abcdef1234567890abcdef'

class ExitRace(unittest.TestCase):
    def test_monitor_failure_simultaneous_with_guard_exit(self):
        for fault in ('abort', 'gpu-dead'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory(dir='/tmp') as path:
                root=Path(path); procs=[]
                try:
                    paths={n:root/(n+'.jsonl') for n in ('memory','gpu','progress')}
                    watches=[]
                    for name, sample in paths.items():
                        sample.write_text('sample\n')
                        p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); procs.append(p)
                        start,_=proc_identity(p.pid)
                        watches += ['--watch', f'{name}:{p.pid}:{start}:{sample}']
                    if fault == 'gpu-dead': procs[1].terminate(); procs[1].wait()
                    targets=[]
                    for name in ('launcher','torchrun'):
                        p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); procs.append(p)
                        start,_=proc_identity(p.pid)
                        targets += ['--target', f'{name}:{p.pid}:{start}']
                    procs[-1].terminate(); procs[-1].wait()
                    if fault == 'abort': (root/'abort').write_text('abort')
                    cmd=[sys.executable,str(ROOT/'tools/experimental/diagnostic_supervision/local_supervisor.py'),
                         *watches,*targets,'--abort-file',str(root/'abort'), '--stop-file',str(root/'stop'),
                         '--log',str(root/'log'),'--stale-seconds','30']
                    result=subprocess.run(cmd, capture_output=True, timeout=5)
                    self.assertNotEqual(result.returncode,0,result.stderr.decode())
                    if fault == 'abort':
                        self.assertIn('abort file already exists', result.stderr.decode())
                    else:
                        record=json.loads((root/'log').read_text().splitlines()[-1])
                        self.assertIn('gpu exited',record['reason'])
                finally:
                    for p in procs:
                        if p.poll() is None: p.terminate()
                    for p in procs: p.wait(timeout=5)

    def test_abort_recorded_while_guard_finishes(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as path:
            root=Path(path); procs=[]; supervisor=None
            try:
                watches=[]
                for name in ('memory','gpu','progress'):
                    sample=root/(name+'.jsonl'); sample.write_text('sample\n')
                    p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); procs.append(p)
                    start,_=proc_identity(p.pid); watches += ['--watch',f'{name}:{p.pid}:{start}:{sample}']
                targets=[]
                for name in ('launcher','torchrun'):
                    p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); procs.append(p)
                    start,_=proc_identity(p.pid); targets += ['--target',f'{name}:{p.pid}:{start}']
                cmd=[sys.executable,str(ROOT/'tools/experimental/diagnostic_supervision/local_supervisor.py'),
                     *watches,*targets,'--abort-file',str(root/'abort'),'--stop-file',str(root/'stop'),
                     '--log',str(root/'log'),'--stale-seconds','30','--interval-seconds','.5']
                supervisor=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                self.assertEqual(supervisor.stdout.readline(),'healthy\n')
                (root/'abort').write_text('abort'); procs[-1].terminate(); procs[-1].wait()
                stdout,stderr=supervisor.communicate(timeout=5)
                self.assertEqual(supervisor.returncode,1,stderr)
                record=json.loads((root/'log').read_text().splitlines()[-1])
                self.assertEqual(record['reason'],'memory guard reported local abort')
            finally:
                if supervisor is not None and supervisor.poll() is None: supervisor.terminate(); supervisor.wait()
                for p in procs:
                    if p.poll() is None: p.terminate()
                for p in procs: p.wait(timeout=5)

    def test_launcher_propagates_failed_supervisor_after_guard_success(self):
        script=(ROOT/'tools/experimental/diagnostic_supervision/train_node.sh').read_text()
        tail=script[script.rindex('wait "$job_pid"\nrc=$?'):]
        with tempfile.TemporaryDirectory(dir='/tmp') as root:
            setup = ("trap 'kill $peer_watch_pid 2>/dev/null || true' EXIT\n"
                     "stage=diagnostic; supervision_failed=0; activity_dir=$1\n"
                     "sleep .1 & job_pid=$!\n"
                     "bash -c 'exit 1' & supervisor_pid=$!\n"
                     "sleep 10 & peer_watch_pid=$!\n")
            result=subprocess.run(['bash','-c',setup+tail,'test',root],capture_output=True,timeout=8)
            self.assertNotEqual(result.returncode,0,result.stderr.decode())

    def test_terminal_peer_and_identity_must_match(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as path:
            root=Path(path); rows=[]
            for i in range(16):
                rows.append(dict(error=None,rank=i,local_rank=i%8,host=f'node-{i//8}',pid=1000+i,
                                 starttime=2000+i,run_id=RUN,iteration=60,committed=True,skipped=False,latch_armed=True))
            marker=dict(version=2,phase='ALL_RANKS_FINAL_LATCHED',run_id=RUN,stop_step=60,
                        world_size=16,local_world_size=8,reports=rows)
            (root/'exit_phase_world16.json').write_text(json.dumps(marker))
            digest=read_marker(root/'exit_phase_world16.json')[1][0]
            release=dict(status='AUTHENTICATED_FINAL_PEER',run_id=RUN,marker_sha256=digest)
            (root/'exit_phase_peer.json').write_text(json.dumps(release))
            peer=SimpleNamespace(verified=lambda got:got==digest,rank_verified=lambda row:True)
            check_finished_evidence(peer,root,RUN,60,'node-0')
            peer.verified=lambda _:False
            with self.assertRaisesRegex(ValueError,'authenticated'): check_finished_evidence(peer,root,RUN,60,'node-0')
            peer.verified=lambda got:got==digest; peer.rank_verified=lambda _:False
            with self.assertRaisesRegex(ValueError,'identity'): check_finished_evidence(peer,root,RUN,60,'node-0')
            peer.rank_verified=lambda _:True; release['run_id']='0'*32
            (root/'exit_phase_peer.json').write_text(json.dumps(release))
            with self.assertRaisesRegex(ValueError,'release'): check_finished_evidence(peer,root,RUN,60,'node-0')

if __name__ == '__main__': unittest.main()
