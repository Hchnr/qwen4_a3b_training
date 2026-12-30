import os
from pathlib import Path
import subprocess
import sys
import pytest

from tools.experimental.flash_replay_node_broadcast import _validate_plan, MAX_BLOCK_BYTES

ROOT=Path(__file__).resolve().parents[2]


def run(*,missing=False):
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'PYTHONPATH':str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH','')}
    if missing:env['FLASH_REPLAY_MISSING_PEER']='1'
    else:env.pop('FLASH_REPLAY_MISSING_PEER',None)
    return subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',
                           str(ROOT/'tests/experimental/flash_replay_node_broadcast_gloo.py')],
                          cwd=ROOT,env=env,text=True,capture_output=True,timeout=30)


def test_world4_each_rank_compare_leader_errors_and_fail_closed():
    result=run()
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert 'baseline_reads=1616 leader_reads=808 independent_compares=1616 max_block=512' in result.stdout
    for rank in range(4):assert f'RANK {rank} SYNTHETIC REPLAY OK' in result.stdout


def test_missing_peer_produces_failure_and_no_success():
    result=run(missing=True)
    assert result.returncode!=0
    assert 'SYNTHETIC REPLAY OK' not in result.stdout


def test_inventory_enforces_exact_bytes_dtype_shape_and_coverage():
    coverage=[{'kind':'shared_dense','name':'integer','dtype':'I64','shape':[2],'total_bytes':16}]
    plan=[{'kind':'shared_dense','name':'integer','offset':0,'size':8},
          {'kind':'shared_dense','name':'integer','offset':8,'size':8}]
    normalized,inventory=_validate_plan(plan,coverage,16)
    assert len(normalized)==2 and inventory[0][2:] == ('I64',(2,),16)
    variants=[([plan[0]],coverage),
              ([plan[0],{**plan[1],'offset':7}],coverage),
              ([plan[0],{**plan[1],'offset':9}],coverage),
              ([plan[0],plan[0]],coverage),
              (plan,[{**coverage[0],'total_bytes':15}]),
              (plan,[{**coverage[0],'dtype':'FP8'}]),
              (plan,[{**coverage[0],'kind':'ple_owner'}]),
              (plan,coverage+[dict(coverage[0])])]
    for candidate,metadata in variants:
        with pytest.raises(ValueError):_validate_plan(candidate,metadata,16)
    with pytest.raises(ValueError):_validate_plan(plan,coverage,MAX_BLOCK_BYTES+1)
