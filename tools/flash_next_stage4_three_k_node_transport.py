"""Bounded private node-group transport for fresh research bindings.

No pickle or disk: only metadata/trace records, via CPU Gloo subgroup whose
members are required to be local ranks of one node. Full user inputs are never
transported. This is not a security boundary against same-user processes; Gloo
transport isolation and group initialization remain caller responsibilities.
All ranks must enter in the same order under a bounded WORLD group timeout.
"""
from dataclasses import asdict
import hashlib
import json
import socket
import torch
import torch.distributed as dist
from qwen_sft.data.loader import Candidate,Delivered
from tools.flash_next_stage4_three_k_binding import PrivateBinding
from tools.flash_next_stage4_three_k_loader import audit_binding

_MAX=1<<20


def _encode(binding,node):
    audit_binding(binding,node)
    def row(item):
        if type(item) is not Delivered or item.skips:raise ValueError('invalid source')
        return {'rank':item.rank,'candidate':asdict(item.candidate),'key':item.key,'chunk':item.chunk,
                'trace':item.trace,'next_worker':item.next_worker,'samples':[row(s) for s in item.samples]}
    payload={'schema':'private-first-update-3k-v1','node':node,'source':[row(x) for x in binding.source_packs],
             'aprime':binding.aprime,'b':binding.b}
    data=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if not 1<=len(data)<=_MAX:raise ValueError('invalid source')
    return data


def _decode(data,node):
    doc=json.loads(data)
    if type(doc) is not dict or set(doc)!={'schema','node','source','aprime','b'} or doc['schema']!='private-first-update-3k-v1' or doc['node']!=node:
        raise ValueError('invalid source')
    def row(x,depth):
        if (type(x) is not dict or set(x)!={'rank','candidate','key','chunk','trace','next_worker','samples'}
                or depth>1 or type(x['candidate']) is not dict
                or set(x['candidate'])!={'global_id','source','worker','epoch','position','index','seed'}
                or any(type(v) is not int or v<0 for v in x['candidate'].values())
                or any(type(x[k]) is not int or x[k]<0 for k in ('rank','chunk','next_worker'))
                or type(x['key']) is not str or len(x['key'])>8192 or type(x['trace']) is not dict
                or type(x['samples']) is not list or (depth and x['samples'])):
            raise ValueError('invalid source')
        return Delivered(x['rank'],Candidate(**x['candidate']),x['key'],x['chunk'],x['trace'],(),
                         x['next_worker'],tuple(row(s,depth+1) for s in x['samples']))
    def groups(value):
        if type(value) is not list:return None
        return tuple(tuple(tuple(tuple(i) if type(i) is list else i for i in pack) for pack in rank) for rank in value)
    binding=PrivateBinding(tuple(row(x,0) for x in doc['source']),groups(doc['aprime']),groups(doc['b']))
    audit_binding(binding,node)
    return binding


def _world_vote(failed):
    backend=dist.get_backend()
    if backend=='gloo':device=torch.device('cpu')
    elif backend=='nccl':device=torch.device('cuda',torch.cuda.current_device())
    else:raise RuntimeError('invalid WORLD backend')
    flag=torch.tensor([int(failed)],dtype=torch.int64,device=device)
    dist.all_reduce(flag,op=dist.ReduceOp.SUM)
    return int(flag.item())==0


def _host_topology(world_size,local_width):
    backend=dist.get_backend()
    if backend=='gloo':device=torch.device('cpu')
    elif backend=='nccl':device=torch.device('cuda',torch.cuda.current_device())
    else:raise RuntimeError('invalid WORLD backend')
    local=hashlib.sha256(socket.gethostname().encode()).digest()
    send=torch.tensor(list(local),dtype=torch.uint8,device=device)
    rows=[torch.empty_like(send) for _ in range(world_size)]
    dist.all_gather(rows,send)
    ids=[bytes(row.cpu().tolist()) for row in rows]
    heads=[ids[i] for i in range(0,world_size,local_width)]
    return (len(set(heads))==len(heads) and
            all(ids[i]==heads[i//local_width] for i in range(world_size)))


def _distribute(binding,*,node_group,node,local_width,world_size):
    if not dist.is_initialized() or dist.get_world_size()!=world_size:
        raise RuntimeError('research WORLD unavailable')
    rank=dist.get_rank();failed=False;data=None;result=None
    try:
        if (type(node) is not int or node not in (0,1) or rank//local_width!=node
                or dist.get_backend(node_group)!='gloo'
                or dist.get_process_group_ranks(node_group)!=list(range(node*local_width,(node+1)*local_width))):
            raise ValueError('invalid node group')
        if rank==node*local_width:data=_encode(binding,node)
        elif binding is not None:raise ValueError('invalid leader')
    except Exception:failed=True
    try:
        if not _host_topology(world_size,local_width):failed=True
        if not _world_vote(failed) or failed:raise RuntimeError('node preparation rejected')
        size=torch.tensor([len(data) if data is not None else 0],dtype=torch.int64)
        dist.broadcast(size,src=node*local_width,group=node_group)
        n=int(size.item())
        tensor=None
        try:
            if not 1<=n<=_MAX:raise ValueError('invalid node payload')
            tensor=torch.tensor(list(data),dtype=torch.uint8) if data is not None else torch.empty(n,dtype=torch.uint8)
        except Exception:failed=True
        if not _world_vote(failed) or failed:raise RuntimeError('node allocation rejected')
        dist.broadcast(tensor,src=node*local_width,group=node_group)
        try:result=_decode(bytes(tensor.tolist()),node)
        except Exception:failed=True
        finally:tensor.zero_();data=None
        node_failed=torch.tensor([int(failed)],dtype=torch.int64)
        dist.all_reduce(node_failed,op=dist.ReduceOp.SUM,group=node_group)
        failed=bool(node_failed.item())
        if not _world_vote(failed) or failed:raise RuntimeError('node validation rejected')
        return result
    except Exception:
        raise RuntimeError('private node transport rejected') from None


def distribute_three_k_node_binding(binding,*,node_group,node):
    return _distribute(binding,node_group=node_group,node=node,local_width=8,world_size=16)
