import os
from pathlib import Path
import subprocess
import sys


def test_world2_agreement_and_failed_install_rollback():
    root=Path(__file__).resolve().parents[2]
    env=os.environ.copy()
    env.update(PYTHONPATH=str(root/'src')+os.pathsep+env.get('PYTHONPATH',''),
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    proc=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',
                         str(root/'tests/experimental/flash_next_expert_residency_gloo.py')],
                        cwd=root,env=env,text=True,capture_output=True,timeout=90)
    assert proc.returncode==0,proc.stdout+'\n'+proc.stderr
    assert 'RANK 0 OK' in proc.stdout and 'RANK 1 OK' in proc.stdout
