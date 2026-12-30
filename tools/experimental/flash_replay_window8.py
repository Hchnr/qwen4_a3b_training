"""CPU/Gloo synthetic eight-block error window. Not training or replay proof."""
import hashlib
import torch
import torch.distributed as dist
from tools.experimental.flash_replay_node_broadcast import _validate_plan, ReplayAbort, MAX_BLOCK_BYTES

WINDOW=8


def verify_window8(plan, coverage, *, world_group, node_group, leader, read_block, actual_block,
                   max_block_bytes=MAX_BLOCK_BYTES):
    rank=dist.get_rank(); world=dist.get_world_size()
    error=None; normalized=inventory=members=None
    try:
        if (dist.get_backend(world_group)!='gloo' or dist.get_backend(node_group)!='gloo'
                or dist.get_world_size(world_group)!=world
                or list(dist.get_process_group_ranks(world_group))!=list(range(world))):
            raise ValueError('requires full WORLD and node Gloo groups')
        normalized,inventory=_validate_plan(plan,coverage,max_block_bytes)
        members=tuple(dist.get_process_group_ranks(node_group))
        if (not members or tuple(sorted(set(members)))!=members or rank not in members
                or type(leader) is not int or leader!=members[0]
                or not callable(read_block) or not callable(actual_block)):
            raise ValueError('invalid node group, leader or reader')
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
    reports=[None]*world
    dist.all_gather_object(reports,{'rank':rank,'plan':normalized,'inventory':inventory,'members':members,
                                   'leader':leader,'error':error},group=world_group)
    if (any(not isinstance(r,dict) or r.get('error') for r in reports)
            or [r.get('rank') for r in reports]!=list(range(world))
            or any((r.get('plan'),r.get('inventory'))!=(reports[0].get('plan'),reports[0].get('inventory')) for r in reports)):
        raise ReplayAbort('WORLD descriptor/reader preflight failed')
    for peer,report in enumerate(reports):
        group=report.get('members')
        if (not isinstance(group,tuple) or peer not in group or report.get('leader')!=group[0]
                or any(type(member) is not int or not 0<=member<world for member in group)
                or any(reports[member].get('members')!=group for member in group)):
            raise ReplayAbort('WORLD node-group partition differs')

    metadata={(kind,name):(dtype,shape) for kind,name,dtype,shape,_ in inventory}
    read_bytes=compared=checked=windows=0
    largest_payload=largest_actual=0
    for start in range(0,len(normalized),WINDOW):
        hashes=[]; problems=[]
        for index,desc in enumerate(normalized[start:start+WINDOW],start):
            block=None;read_failed=False
            if rank==leader:
                try:
                    block,dtype,shape=read_block(desc)
                    if (not isinstance(block,bytes) or len(block)!=desc[3]
                            or (dtype,tuple(shape))!=metadata[desc[:2]]):
                        raise ValueError('invalid source')
                    read_bytes+=len(block)
                except Exception:
                    read_failed=True
            # A failed leader still broadcasts a same-size placeholder. Every
            # participant continues in the predetermined order until the gate.
            status=torch.tensor([int(read_failed)],dtype=torch.int32)
            dist.broadcast(status,src=leader,group=node_group)
            if rank==leader and read_failed:block=bytes(desc[3])
            payload=(torch.frombuffer(bytearray(block),dtype=torch.uint8) if rank==leader
                     else torch.empty(desc[3],dtype=torch.uint8))
            largest_payload=max(largest_payload,payload.numel())
            dist.broadcast(payload,src=leader,group=node_group)
            hashes.append(hashlib.sha256(payload.numpy().tobytes()).digest())
            if status.item():problems.append((index,'source'))
            try:
                actual,dtype,shape=actual_block(desc)
                if (not isinstance(actual,bytes) or len(actual)!=desc[3]
                        or (dtype,tuple(shape))!=metadata[desc[:2]]):
                    raise ValueError('invalid actual')
                largest_actual=max(largest_actual,len(actual))
                compared+=len(actual);checked+=1
                if not torch.equal(payload,torch.frombuffer(bytearray(actual),dtype=torch.uint8)):
                    raise ValueError('rank-local difference')
            except Exception:
                problems.append((index,'actual'))
            del payload,block
        reports=[None]*world
        dist.all_gather_object(reports,{'hashes':hashes,'problems':problems},group=world_group)
        windows+=1
        if (any(not isinstance(x,dict) or x.get('problems') for x in reports)
                or any(x.get('hashes')!=reports[0].get('hashes') for x in reports)):
            raise ReplayAbort(f'WORLD window failed at block {start}')
    return {'blocks_compared':checked,'local_comparison_bytes':compared,
            'leader_source_read_bytes':read_bytes,'windows':windows,
            'max_reference_block_bytes':max_block_bytes,
            'largest_payload_bytes':largest_payload,'largest_actual_bytes':largest_actual}
