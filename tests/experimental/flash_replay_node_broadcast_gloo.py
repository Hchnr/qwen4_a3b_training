"""WORLD4 synthetic, two node-groups; never reads real model weights."""
from datetime import timedelta
import os
import sys
from pathlib import Path

import torch.distributed as dist

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.experimental.flash_replay_node_broadcast import ReplayAbort,verify_shared_blocks

dist.init_process_group('gloo',timeout=timedelta(seconds=8))
rank=dist.get_rank()
if os.environ.get('FLASH_REPLAY_MISSING_PEER')=='1' and rank==3:
    os._exit(23)
world=dist.group.WORLD
# All ranks create both groups in the same order, including nonmembers.
groups=[dist.new_group(ranks=[0,1],backend='gloo',timeout=timedelta(seconds=8)),
        dist.new_group(ranks=[2,3],backend='gloo',timeout=timedelta(seconds=8))]
node=rank//2;group=groups[node];leader=node*2
plan=[{'kind':'shared_dense','name':'embedding','offset':0,'size':128},
      {'kind':'shared_expert','name':'expert','offset':0,'size':256},
      {'kind':'shared_expert','name':'expert','offset':256,'size':20}]
coverage=[{'kind':'shared_dense','name':'embedding','dtype':'BF16','shape':[64],'total_bytes':128},
          {'kind':'shared_expert','name':'expert','dtype':'BF16','shape':[138],'total_bytes':276}]

def expected(desc):
    _,name,offset,size=desc
    seed=sum(name.encode())+offset
    return bytes((seed+i)%256 for i in range(size))


def case(label,*,bad_rank=None,leader_failure=None,wrong_size=False,plan_change=False,ple=False,
         oversized=False,leader_mismatch=False,raise_actual=False,missing_tail=False,wrong_dtype=False,
         inventory_mismatch=False,source_dtype=False,divergent_source=False):
    local_plan=[dict(item) for item in plan]
    local_coverage=[dict(item) for item in coverage]
    if plan_change and rank==1:local_plan[1]['offset']+=1
    if ple:local_plan[1]['kind']='ple_owner'
    if oversized:local_plan[0]['size']=513
    if missing_tail:local_plan.pop()
    if inventory_mismatch and rank==1:local_coverage[1]['shape']=[139]
    reads=[];compares=[]
    def read(desc):
        reads.append(desc)
        if leader_failure==rank and desc[1]=='expert':raise OSError('synthetic read failure')
        data=expected(desc)
        if divergent_source and rank==2 and desc[1]=='expert':data=bytes([data[0]^1])+data[1:]
        if wrong_size and rank==0 and desc[1]=='embedding':data=data[:-1]
        dtype='I64' if source_dtype and rank==0 and desc[1]=='embedding' else 'BF16'
        return data,dtype,[64] if desc[1]=='embedding' else [138]
    def actual(desc):
        compares.append(desc)
        if raise_actual and rank==bad_rank and desc[1]=='expert':raise ValueError('synthetic rank comparison failure')
        data=expected(desc)
        if divergent_source and rank in (2,3) and desc[1]=='expert':data=bytes([data[0]^1])+data[1:]
        if rank==bad_rank and desc[1]=='expert' and not wrong_dtype:data=bytes([data[0]^1])+data[1:]
        dtype='I64' if wrong_dtype and rank==bad_rank and desc[1]=='expert' else 'BF16'
        return data,dtype,[64] if desc[1]=='embedding' else [138]
    try:
        result=verify_shared_blocks(local_plan,local_coverage,world_group=world,node_group=group,
            leader=leader+(1 if leader_mismatch and rank==1 else 0),read_block=read,
            actual_block=actual,max_block_bytes=512)
        outcome={'ok':True,'result':result,'reads':len(reads),'compares':len(compares)}
    except ReplayAbort as exc:
        outcome={'ok':False,'error':str(exc),'reads':len(reads),'compares':len(compares)}
    reports=[None]*4;dist.all_gather_object(reports,outcome)
    if label=='success':
        assert all(row['ok'] for row in reports),reports
        assert [row['reads'] for row in reports]==[3,0,3,0]
        assert [row['compares'] for row in reports]==[3,3,3,3]
        assert sum(row['result']['leader_source_read_bytes'] for row in reports)==808
        assert sum(row['result']['local_comparison_bytes'] for row in reports)==1616
        assert all(row['result']['max_reference_block_bytes']==512 for row in reports)
        if rank==0:
            print('SYNTHETIC_LOGICAL_BYTES baseline_reads=1616 leader_reads=808 independent_compares=1616 max_block=512',flush=True)
    else:
        assert all(not row['ok'] for row in reports),reports
        assert len({row['error'] for row in reports})==1,reports
        if label.startswith('bad_rank') or label in ('compare_exception','actual_dtype'):
            assert all(row['compares']==2 for row in reports),reports
        elif label.startswith('read_failure') or label=='divergent_source':
            assert all(row['compares']==1 for row in reports),reports
            if label=='divergent_source':assert reports[0]['error']=='WORLD reference content differs at block 1'
        else:
            assert all(row['compares']==0 for row in reports),reports
    dist.barrier()

case('success')
for bad in range(4):case(f'bad_rank_{bad}',bad_rank=bad)
case('compare_exception',bad_rank=2,raise_actual=True)
case('actual_dtype',bad_rank=1,wrong_dtype=True)
for bad_leader in (0,2):case(f'read_failure_{bad_leader}',leader_failure=bad_leader)
case('wrong_size',wrong_size=True)
case('plan_mismatch',plan_change=True)
case('ple_forbidden',ple=True)
case('too_large',oversized=True)
case('missing_tail',missing_tail=True)
case('inventory_mismatch',inventory_mismatch=True)
case('source_dtype',source_dtype=True)
case('divergent_source',divergent_source=True)
case('leader_mismatch',leader_mismatch=True)
print(f'RANK {rank} SYNTHETIC REPLAY OK',flush=True)
dist.destroy_process_group()
