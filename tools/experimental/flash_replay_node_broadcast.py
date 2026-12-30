"""Synthetic CPU/Gloo reference-block sharing prototype, NEVER used by training.

All participants must have an identical ordered descriptor plan and compare
against their own actual tensor. PLE owner ranges are intentionally unsupported.
The caller owns process-group creation, timeouts, and job-level cleanup.
"""
from __future__ import annotations

import hashlib
import math
import torch
import torch.distributed as dist

MAX_BLOCK_BYTES=16*1024*1024


class ReplayAbort(RuntimeError):
    pass


def _validate_plan(plan, coverage, max_block_bytes):
    if type(max_block_bytes) is not int or not 1<=max_block_bytes<=MAX_BLOCK_BYTES:
        raise ValueError('invalid maximum reference block size')
    if not isinstance(plan,(list,tuple)) or not plan:
        raise ValueError('nonempty ordered reference plan required')
    if not isinstance(coverage,(list,tuple)) or not coverage:
        raise ValueError('nonempty expected tensor coverage required')
    inventory={}
    for entry in coverage:
        if (not isinstance(entry,dict) or set(entry)!={'kind','name','dtype','shape','total_bytes'}
                or entry['kind'] not in ('shared_dense','shared_expert')
                or not isinstance(entry['name'],str) or not entry['name']
                or entry['dtype'] not in ('BF16','I64') or not isinstance(entry['shape'],(list,tuple))
                or any(type(x) is not int or x<=0 for x in entry['shape'])
                or type(entry['total_bytes']) is not int or not 1<=entry['total_bytes']<=2**50):
            raise ValueError('invalid expected tensor metadata')
        key=(entry['kind'],entry['name'])
        itemsize={'BF16':2,'I64':8}[entry['dtype']]
        if key in inventory or math.prod(entry['shape'])*itemsize!=entry['total_bytes']:
            raise ValueError('duplicate tensor or inconsistent expected shape/dtype/size')
        inventory[key]=(entry['dtype'],tuple(entry['shape']),entry['total_bytes'])
    result=[]
    offsets={key:0 for key in inventory}
    for item in plan:
        if (not isinstance(item,dict) or set(item)!={'kind','name','offset','size'}
                or item['kind'] not in ('shared_dense','shared_expert')
                or not isinstance(item['name'],str) or not item['name']
                or type(item['offset']) is not int or item['offset']<0
                or type(item['size']) is not int or not 1<=item['size']<=max_block_bytes):
            raise ValueError('unsupported reference descriptor or block size')
        key=(item['kind'],item['name'])
        if key not in inventory or item['offset']!=offsets[key]:
            raise ValueError('unknown tensor or missing/out-of-order source byte interval')
        offsets[key]+=item['size']
        if offsets[key]>inventory[key][2]:raise ValueError('source byte interval exceeds tensor')
        result.append((item['kind'],item['name'],item['offset'],item['size']))
    if len(set(result))!=len(result):
        raise ValueError('duplicate reference descriptor')
    if any(offsets[key]!=value[2] for key,value in inventory.items()):
        raise ValueError('incomplete source tensor coverage')
    return tuple(result),tuple((kind,name,*inventory[(kind,name)]) for kind,name in sorted(inventory))


def verify_shared_blocks(plan, coverage, *, world_group, node_group, leader, read_block, actual_block,
                         max_block_bytes=MAX_BLOCK_BYTES):
    """Synchronous all-rank plan agreement and independent byte comparison.

    The reference bytes are read only by each node leader. No model or source
    file is opened here: read_block and actual_block are supplied by the toy
    harness. All normal error paths execute the same WORLD decision before
    returning; abrupt process/transport failure instead requires outer timeout
    and process-tree cleanup. This is not a verified replacement for replay.
    """
    rank=dist.get_rank();world=dist.get_world_size()
    error=None;normalized=None;inventory=None;members=None
    try:
        if (not dist.is_initialized() or dist.get_backend(world_group)!='gloo'
                or dist.get_backend(node_group)!='gloo'
                or dist.get_world_size(world_group)!=world
                or list(dist.get_process_group_ranks(world_group))!=list(range(world))):
            raise ValueError('requires a full WORLD Gloo group and node Gloo group')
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

    metadata={(kind,name):(dtype,shape) for kind,name,dtype,shape,_total in inventory}
    read_bytes=compared_bytes=checked_blocks=0
    for index,descriptor in enumerate(normalized):
        block=None;local_read_error=None
        if rank==leader:
            try:
                block,source_dtype,source_shape=read_block(descriptor)
                if not isinstance(block,bytes) or len(block)!=descriptor[3]:
                    raise ValueError('reference reader returned wrong size or type')
                if (source_dtype,tuple(source_shape))!=metadata[descriptor[:2]]:
                    raise ValueError('reference dtype or shape differs from inventory')
                read_bytes+=len(block)
            except Exception as exc:
                local_read_error=exc
        ok=torch.tensor([int(local_read_error is None)],dtype=torch.int32)
        dist.broadcast(ok,src=leader,group=node_group)
        failed=torch.tensor([int(ok.item()!=1)],dtype=torch.int32)
        dist.all_reduce(failed,op=dist.ReduceOp.SUM,group=world_group)
        if failed.item():
            raise ReplayAbort(f'WORLD reference read failed at block {index}') from local_read_error
        payload=(torch.frombuffer(bytearray(block),dtype=torch.uint8) if rank==leader
                 else torch.empty(descriptor[3],dtype=torch.uint8))
        dist.broadcast(payload,src=leader,group=node_group)
        # Agreement also covers a bad node-local source that happens to match
        # all rank-local weights on that node. It is not an external source proof.
        digest=hashlib.sha256(payload.numpy().tobytes()).digest()
        digests=[None]*world
        dist.all_gather_object(digests,digest,group=world_group)
        if any(item!=digests[0] for item in digests):
            raise ReplayAbort(f'WORLD reference content differs at block {index}')
        comparison_error=None
        try:
            actual,actual_dtype,actual_shape=actual_block(descriptor)
            if not isinstance(actual,bytes) or len(actual)!=descriptor[3]:
                raise ValueError('rank-local actual block has wrong size or type')
            if (actual_dtype,tuple(actual_shape))!=metadata[descriptor[:2]]:
                raise ValueError('rank-local dtype or shape differs from inventory')
            compared_bytes+=len(actual);checked_blocks+=1
            if not torch.equal(payload,torch.frombuffer(bytearray(actual),dtype=torch.uint8)):
                raise ValueError('rank-local weight mismatch')
        except Exception as exc:
            comparison_error=exc
        failed=torch.tensor([int(comparison_error is not None)],dtype=torch.int32)
        dist.all_reduce(failed,op=dist.ReduceOp.SUM,group=world_group)
        if failed.item():
            raise ReplayAbort(f'WORLD rank-local comparison failed at block {index}') from comparison_error
    return {'rank':rank,'blocks_compared':checked_blocks,'local_comparison_bytes':compared_bytes,
            'leader_source_read_bytes':read_bytes,'max_reference_block_bytes':max_block_bytes,
            'scope':'synthetic node-broadcast CPU comparison only; NOT PRODUCTION REPLAY'}
