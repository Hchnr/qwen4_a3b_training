"""Optional startup prewarm of the exact default Megatron token DP group.

This moves one dummy collective before the first batch. It is not a guarantee
that later activations or NCCL allocations will fit. All training collectives
and loss scaling remain unchanged.
"""
import json
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist


def _warm(group, device):
    value=torch.ones((), dtype=torch.int32, device=device)
    started=time.monotonic_ns()
    dist.all_reduce(value, group=group)
    if device.type=='cuda':torch.cuda.synchronize(device)
    if value.item()!=dist.get_world_size(group):raise RuntimeError('token DP prewarm result rejected')
    return time.monotonic_ns()-started


def prewarm_token_dp(callback):
    if not dist.is_initialized() or dist.get_world_size()!=16 or dist.get_backend()!='nccl':
        raise RuntimeError('token DP prewarm requires WORLD16 NCCL')
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel.schedules import _build_default_pg_collection
    collection=_build_default_pg_collection()
    group=getattr(collection,'dp_cp_gtp_remat',None) or collection.dp_cp
    expected=parallel_state.get_data_parallel_group(with_context_parallel=True,partial_data_parallel=False)
    if (group is not expected or dist.get_backend(group)!='nccl'
            or dist.get_process_group_ranks(group)!=list(range(16))):
        raise RuntimeError('token DP prewarm group identity rejected')
    device=torch.device('cuda',torch.cuda.current_device())
    def snapshot():
        free,total=torch.cuda.mem_get_info(device)
        return {'allocated_bytes':torch.cuda.memory_allocated(device),
                'reserved_bytes':torch.cuda.memory_reserved(device),
                'free_bytes':free,'total_bytes':total,
                'allocation_retries':torch.cuda.memory_stats(device).get('num_alloc_retries',0)}
    before=snapshot();elapsed=_warm(group,device);after=snapshot()
    root=Path(callback.out).parent.resolve(strict=True)
    if not root.is_relative_to('/tmp'):raise ValueError('token DP prewarm output rejected')
    target=root/'research_token_dp_prewarm';target.mkdir(mode=0o700,exist_ok=True)
    rank=dist.get_rank()
    fd=os.open(target/f'rank_{rank:05d}.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump({'rank':rank,'elapsed_ns':elapsed,'before':before,'after':after,
                   'scope':'one-time startup, before measured training windows'},stream,sort_keys=True)
        stream.write('\n')
