"""CPU-only WORLD4 synthetic protocol tests, no model weights."""
from datetime import timedelta
import os, sys, time
from pathlib import Path
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.experimental.flash_replay_node_broadcast import ReplayAbort, verify_shared_blocks
from tools.experimental.flash_replay_window8 import verify_window8

dist.init_process_group('gloo',timeout=timedelta(seconds=8))
rank=dist.get_rank()
if os.environ.get('FLASH_REPLAY_MISSING_PEER')=='1' and rank==3:os._exit(23)
groups=[dist.new_group(ranks=[0,1],backend='gloo',timeout=timedelta(seconds=8)),
        dist.new_group(ranks=[2,3],backend='gloo',timeout=timedelta(seconds=8))]
group=groups[rank//2]; leader=(rank//2)*2
plan=[{'kind':'shared_expert','name':'expert','offset':i*128,'size':128} for i in range(10)]
coverage=[{'kind':'shared_expert','name':'expert','dtype':'BF16','shape':[640],'total_bytes':1280}]
def block(desc):return bytes(((desc[2]//128+j)%256 for j in range(desc[3])))

def test(label,*,bad_rank=None,bad_at=None,read_rank=None,order=False,diverge=False):
    local=[dict(x) for x in plan]
    if order and rank==1:local[2],local[3]=local[3],local[2]
    reads=[];compares=[]
    def read(desc):
        i=desc[2]//128;reads.append(i)
        if rank==read_rank and i==bad_at:raise OSError('injected')
        data=block(desc)
        if diverge and rank==2 and i==bad_at:data=bytes([data[0]^1])+data[1:]
        return data,'BF16',[640]
    def actual(desc):
        i=desc[2]//128;compares.append(i);data=block(desc)
        if ((rank==bad_rank or (diverge and rank in (2,3))) and i==bad_at):
            data=bytes([data[0]^1])+data[1:]
        return data,'BF16',[640]
    try:
        result=verify_window8(local,coverage,world_group=dist.group.WORLD,node_group=group,leader=leader,
                              read_block=read,actual_block=actual,max_block_bytes=128)
        report={'ok':True,'result':result,'reads':reads,'compares':compares}
    except ReplayAbort as exc:
        report={'ok':False,'error':str(exc),'reads':reads,'compares':compares}
    all_reports=[None]*4;dist.all_gather_object(all_reports,report)
    if label=='success':
        assert all(r['ok'] for r in all_reports),all_reports
        assert all(r['compares']==list(range(10)) for r in all_reports),all_reports
        assert [len(r['reads']) for r in all_reports]==[10,0,10,0]
        assert all(r['result']['windows']==2 and r['result']['max_reference_block_bytes']==128 for r in all_reports)
        assert all(r['result']['largest_payload_bytes']==128 and r['result']['largest_actual_bytes']==128 for r in all_reports)
        assert sum(r['result']['leader_source_read_bytes'] for r in all_reports)==2560
        assert sum(r['result']['local_comparison_bytes'] for r in all_reports)==5120
    else:
        assert all(not r['ok'] for r in all_reports),all_reports
        assert len({r['error'] for r in all_reports})==1,all_reports
        n=0 if order else (8 if bad_at<8 else 10)
        assert all(r['compares']==list(range(n)) for r in all_reports),all_reports
        if not order:assert all(r['error']==f'WORLD window failed at block {0 if bad_at<8 else 8}' for r in all_reports)
    dist.barrier()

test('success')
for bad_rank in range(4):
    for position in (0,3,7,8,9):test('bad',bad_rank=bad_rank,bad_at=position)
for source_rank in (0,2):
    for position in (0,3,7,8,9):test('read',read_rank=source_rank,bad_at=position)
for position in (0,7,9):test('diverge',bad_at=position,diverge=True)
test('order',order=True)
# Same WORLD4 synthetic protocol and fixed payload, sequential rough CPU timings;
# not representative of real 16-rank startup or a speed claim.
def read(d):return block(d),'BF16',[640]
def actual(d):return block(d),'BF16',[640]
for fn in (verify_shared_blocks,verify_window8):
    dist.barrier();t=time.monotonic()
    fn(plan,coverage,world_group=dist.group.WORLD,node_group=group,leader=leader,
       read_block=read,actual_block=actual,max_block_bytes=128)
    elapsed=time.monotonic()-t;times=[None]*4;dist.all_gather_object(times,elapsed)
    if rank==0:print(f'SYNTHETIC_CPU {fn.__name__} max_rank_seconds={max(times):.6f}',flush=True)
print(f'RANK {rank} WINDOW8 OK',flush=True)
dist.destroy_process_group()
