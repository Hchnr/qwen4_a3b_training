"""Local four-process CPU integration; never opens real weights or CUDA."""
from pathlib import Path
from unittest import TestCase, main
import os
import subprocess
import sys


ROOT=Path(__file__).resolve().parents[2]


class TestExpertBroadcast(TestCase):
    def test_synthetic_ep8_multisource_broadcast_and_faults(self):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
             'PYTHONPATH':str(ROOT),'TMPDIR':'/tmp'}
        result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',
            str(ROOT/'tests/experimental/flash_replay_expert_broadcast_gloo.py')],
            cwd=ROOT,env=env,text=True,capture_output=True,timeout=60)
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
        for rank in range(4):self.assertIn(f'RANK {rank} SYNTHETIC_EP8_OWNER_BROADCAST_OK',result.stdout)


if __name__=='__main__': main()
