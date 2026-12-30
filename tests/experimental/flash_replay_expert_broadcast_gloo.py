"""WORLD4 CPU-only transport test, simulating EP8 ownership; not real replay."""
from datetime import timedelta
import hashlib
import json

import torch
import torch.distributed as dist

from tools.experimental.flash_replay_expert_descriptors import grouped_expert_descriptors
from tools.experimental.flash_replay_node_broadcast import ReplayAbort
from tools.experimental.flash_replay_window8 import verify_window8


dist.init_process_group('gloo',timeout=timedelta(seconds=15))
rank=dist.get_rank()
assert dist.get_world_size()==4
groups=[dist.new_group(ranks=[0,1],backend='gloo',timeout=timedelta(seconds=15)),
        dist.new_group(ranks=[2,3],backend='gloo',timeout=timedelta(seconds=15))]
group=groups[rank//2];leader=(rank//2)*2

# Sixteen experts / eight virtual EP owners; this WORLD4 process owns two
# virtual owners, each with two experts. The mapping is not real EP8.
sources={'a':torch.arange(16*5*3,dtype=torch.float32).reshape(16,5,3).to(torch.bfloat16),
         'b':(torch.arange(16*3*2,dtype=torch.float32).reshape(16,3,2)+1000).to(torch.bfloat16)}
inventory=[{'name':name,'dtype':'BF16','shape':tuple(value.shape),'total_bytes':value.numel()*2}
           for name,value in sources.items()]
observed=[{'name':'b','local_expert':0},{'name':'a','local_expert':1},
          {'name':'b','local_expert':1},{'name':'a','local_expert':0}]
plan,coverage,lookup=grouped_expert_descriptors(inventory,('a','b'),observed,ep_size=8,
                                                chunk_rows=2,max_block_bytes=12)
assert len(plan)==80 and len(coverage)==32

# Vary both owner and local enumeration order. Synthetic all_gather models an
# already exported full weight on each rank, not the real Megatron export.
owned=[(name,expert) for name in sources for expert in range(16) if (expert//2)%4==rank]
if rank%2:owned.reverse()
else:owned=owned[1:]+owned[:1]
local=[(name,expert,sources[name][expert].clone()) for name,expert in owned]
orders=[None]*4
plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
dist.all_gather_object(orders,{'plan_hash':plan_hash,'local_order':owned})
assert len({x['plan_hash'] for x in orders})==1
assert len({tuple(x['local_order']) for x in orders})==4

def gather_owned(label):
    own=list(local)
    if label=='missing_owner' and rank==0:own.pop()
    if label=='duplicate_owner' and rank==1:own.append(('a',0,sources['a'][0].clone()))
    all_owned=[None]*4
    dist.all_gather_object(all_owned,own)
    merged={}
    for entry in all_owned:
        for name,expert,tensor in entry:
            key=(name,expert)
            if key in merged:raise RuntimeError('duplicate synthetic owner')
            merged[key]=tensor
    if set(merged)!={(name,e) for name in sources for e in range(16)}:
        raise RuntimeError('missing synthetic owner')
    return merged

actual=gather_owned('success')
for label in ('missing_owner','duplicate_owner'):
    try:
        gather_owned(label)
        message='unexpected success'
    except RuntimeError as exc:
        message=str(exc)
    messages=[None]*4
    dist.all_gather_object(messages,message)
    expected='missing synthetic owner' if label=='missing_owner' else 'duplicate synthetic owner'
    assert all(item==expected for item in messages),messages

def raw(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

def block_bytes(desc,*,reference):
    kind,virtual,offset,size=desc
    assert kind=='shared_expert'
    item=lookup[virtual];name=item['source_name'];expert=item['expert_index']
    tensor=sources[name][expert] if reference else actual[name,expert]
    return raw(tensor)[offset:offset+size], 'BF16',tuple(tensor.shape)


def run_case(label):
    local_plan=[dict(v) for v in plan]
    if label=='missing_descriptor' and rank==3:local_plan.pop()
    index_by_descriptor={(x['kind'],x['name'],x['offset'],x['size']):i for i,x in enumerate(plan)}
    accesses=[];reads=[]
    def read(desc):
        i=index_by_descriptor[desc];reads.append(i)
        value,dtype,shape=block_bytes(desc,reference=True)
        if label=='source_read_failure' and rank==2 and i==7:raise OSError('injected read failure')
        if label=='divergent_node' and rank==2 and i==77:value=bytes([value[0]^1])+value[1:]
        return value,dtype,shape
    def compare(desc):
        i=index_by_descriptor[desc];item=lookup[desc[1]]
        accesses.append((i,item['source_name'],item['expert_index']))
        if label=='missing_rank_expert' and rank==1 and i==17:raise KeyError('injected missing expert')
        value,dtype,shape=block_bytes(desc,reference=False)
        if label=='corrupt_rank_expert' and rank==3 and i==8:value=bytes([value[0]^1])+value[1:]
        # Both ranks on node two match its altered source; WORLD hashes must
        # still reject the cross-node disagreement.
        if label=='divergent_node' and rank in (2,3) and i==77:value=bytes([value[0]^1])+value[1:]
        return value,dtype,shape
    try:
        result=verify_window8(local_plan,coverage,world_group=dist.group.WORLD,node_group=group,
                              leader=leader,read_block=read,actual_block=compare,max_block_bytes=12)
        report={'ok':True,'result':result,'accesses':accesses,'reads':reads}
    except ReplayAbort as exc:
        report={'ok':False,'error':str(exc),'accesses':accesses,'reads':reads}
    reports=[None]*4;dist.all_gather_object(reports,report)
    if label=='success':
        assert all(x['ok'] for x in reports),reports
        for owner_rank,row in enumerate(reports):
            assert [x[0] for x in row['accesses']]==list(range(80))
            # Each rank compared every source/expert, including experts owned
            # by another process under the synthetic ownership layout.
            assert {(name,e) for _,name,e in row['accesses']}==set(actual)
            assert any((e//2)%4 != owner_rank for _,_,e in row['accesses'])
            assert row['result']['blocks_compared']==80 and row['result']['windows']==10
        assert [len(x['reads']) for x in reports]==[80,0,80,0]
        assert sum(x['result']['leader_source_read_bytes'] for x in reports)==2*sum(s['total_bytes'] for s in inventory)
        assert sum(x['result']['local_comparison_bytes'] for x in reports)==4*sum(s['total_bytes'] for s in inventory)
    else:
        assert all(not x['ok'] for x in reports),reports
        assert len({x['error'] for x in reports})==1,reports
        if label=='missing_descriptor':
            assert reports[0]['error']=='WORLD descriptor/reader preflight failed'
            assert all(not x['accesses'] for x in reports)
        else:
            start={'source_read_failure':0,'corrupt_rank_expert':8,'missing_rank_expert':16,'divergent_node':72}[label]
            assert reports[0]['error']==f'WORLD window failed at block {start}',reports
    dist.barrier()


for case in ('success','source_read_failure','corrupt_rank_expert','missing_rank_expert',
             'divergent_node','missing_descriptor'):
    run_case(case)
print(f'RANK {rank} SYNTHETIC_EP8_OWNER_BROADCAST_OK',flush=True)
dist.destroy_process_group()
