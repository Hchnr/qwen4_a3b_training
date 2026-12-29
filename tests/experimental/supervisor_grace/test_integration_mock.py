"""Synthetic producer -> registry -> supervisor handshake, no real process or GPU."""
import json
import tempfile
import unittest
from pathlib import Path

from exit_grace import ExitGraceSupervisor, registered_rank_verifier
from local_supervisor import Identity, Supervisor, Watch
from qwen_sft.megatron.flash_next.exit_phase import validate_exit_reports
from qwen_sft.megatron.flash_next.exit_rank_registry import RankRegistry

RUN = '1234567890abcdef1234567890abcdef'
ROOT = (100, 200)

class IntegrationMock(unittest.TestCase):
    def test_registered_eight_then_world_marker_then_bounded_grace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            registry = RankRegistry(root_identity=ROOT, node=0, output=path, run_id=RUN, host='node-a')
            entries = {ROOT: None, **{(1000+i, 2000+i): None for i in range(8)}}
            def tree(_): return ROOT, dict(entries), []
            def proc_stat(pid): return {'state':'R','start_ticks':2000+pid-1000}
            def cmd(pid): return [b'python',b'-m',b'qwen_sft.train',b'--out',str(path).encode(),b'--diagnostic-exit-grace']
            def env(pid):
                r=pid-1000
                return {b'RANK':str(r).encode(),b'LOCAL_RANK':str(r).encode(),b'LOCAL_WORLD_SIZE':b'8',
                        b'WORLD_SIZE':b'16',b'QWEN_DIAGNOSTIC_EXIT_RUN_ID':RUN.encode()}
            self.assertTrue(registry.observe(process_tree=tree,proc_stat=proc_stat,cmdline=cmd,selected_env=env))
            verifier=registered_rank_verifier(registry.snapshot(),root_identity=ROOT)
            reports = [{'rank':r,'local_rank':r%8,'local_world_size':8,'run_id':RUN,'iteration':60,
                        'committed':True,'skipped':False,'host':'node-a' if r<8 else 'node-b',
                        'pid':1000+r,'starttime':2000+r,'error':None} for r in range(16)]
            record=validate_exit_reports(reports,run_id=RUN,stop_step=60)
            marker=path/'exit_phase_world16.json'
            marker.write_text(json.dumps(record))
            self.assertFalse(registry.observe(process_tree=tree,proc_stat=proc_stat,cmdline=cmd,selected_env=env))
            dead=set(); watches=[]
            for i,name in enumerate(('memory','gpu','progress')):
                watch=Watch(Identity(name,3000+i,4000+i),path/(name+'.jsonl'))
                watch.path.write_text('ok\n');watches.append(watch)
            guard=Supervisor(watches,[],path/'memory.abort',30,0,alive=lambda x:x.name not in dead)
            gate=ExitGraceSupervisor(guard,marker=marker,run_id=RUN,stop_step=60,hostname='node-a',
                                     grace_seconds=20,rank_identity_verified=verifier)
            self.assertIsNone(gate.check(0));dead.add('gpu')
            self.assertIsNone(gate.check(10**9))
            dead.remove('gpu')
            for watch in watches:
                with watch.path.open('a') as f: f.write('ok\n')
            self.assertEqual(gate.check(21*10**9),'end-stage grace deadline exceeded')

if __name__ == '__main__': unittest.main(verbosity=2)
