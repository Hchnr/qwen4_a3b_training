import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]

def run(missing=False):
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'PYTHONPATH':str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH','')}
    if missing:env['FLASH_REPLAY_MISSING_PEER']='1'
    else:env.pop('FLASH_REPLAY_MISSING_PEER',None)
    return subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',
                           str(ROOT/'tests/experimental/flash_replay_window8_gloo.py')],cwd=ROOT,
                          env=env,text=True,capture_output=True,timeout=40)

def test_window8_faults_and_each_rank_compares(capsys):
    result=run()
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert result.stdout.count('WINDOW8 OK')==4
    assert 'SYNTHETIC_CPU verify_window8' in result.stdout
    assert 'SYNTHETIC_CPU verify_shared_blocks' in result.stdout
    print(result.stdout)

def test_missing_peer_fails_closed():
    result=run(missing=True)
    assert result.returncode!=0
    assert 'WINDOW8 OK' not in result.stdout
