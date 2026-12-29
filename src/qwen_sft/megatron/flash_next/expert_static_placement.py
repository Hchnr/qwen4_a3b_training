"""Experimental static expert migration primitive; never installed by the recipe.

Call only on freshly imported unwrapped expert weights before constructing FSDP
or the optimizer. Every WORLD rank must call in the same layer and parameter
order; ``ep_group`` must be the rank's actual expert-parallel group. The
permutation maps physical expert slots to original semantic expert IDs, and
must be identical across every EP/EDP group. Failure during a collective or
copy can leave partially migrated weights: abandon the entire job and replay
fresh initialization, do not retry or save that model.

This is not checkpoint/resume support. Checkpoints created after permutation
have different physical parameter meanings and must not be saved or resumed by
existing code. The route transform expects the pinned alltoall router's dense
probabilities and boolean mask. No production integration or GPU validation is
provided by this module.
"""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json

import torch
import torch.distributed as dist


def validate_permutation(new_to_old: Sequence[int], *, ep_size: int) -> tuple[int, ...]:
    if (type(ep_size) is not int or ep_size <= 0 or not isinstance(new_to_old, (tuple, list))
            or not new_to_old or len(new_to_old) % ep_size):
        raise ValueError('permutation length must be positive and divisible by EP size')
    result = tuple(new_to_old)
    if any(type(i) is not int for i in result) or sorted(result) != list(range(len(result))):
        raise ValueError('permutation must contain each semantic expert ID exactly once')
    return result


def placement_digest(new_to_old: Sequence[int], *, ep_size: int) -> str:
    value = validate_permutation(new_to_old, ep_size=ep_size)
    data = json.dumps({'new_to_old': value, 'ep_size': ep_size}, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


def remap_dense_routing(probs: torch.Tensor, routing_map: torch.Tensor,
                        new_to_old: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map dense original-semantic columns to physical slots after top-k selection.

    The selection itself stays on original logits, including original tie
    breaking. ``new_to_old`` must be a previously validated device-local index.
    This operation remains differentiable with respect to probabilities.
    """
    if (not isinstance(probs, torch.Tensor) or not isinstance(routing_map, torch.Tensor)
            or probs.ndim != 2 or routing_map.shape != probs.shape or routing_map.dtype != torch.bool
            or not isinstance(new_to_old, torch.Tensor) or new_to_old.dtype != torch.long
            or new_to_old.ndim != 1 or new_to_old.numel() != probs.shape[-1]
            or new_to_old.device != probs.device or routing_map.device != probs.device):
        raise ValueError('expected colocated dense probabilities, bool routing and expert index')
    return probs.index_select(1, new_to_old), routing_map.index_select(1, new_to_old)


def _local_preflight(layer_name, tensors, new_to_old, ep_group):
    if not dist.is_initialized():
        raise ValueError('initialized WORLD process group required')
    if not isinstance(layer_name, str) or not layer_name:
        raise ValueError('stable nonempty layer name required')
    ep_ranks = tuple(dist.get_process_group_ranks(ep_group))
    ep = len(ep_ranks)
    perm = validate_permutation(new_to_old, ep_size=ep)
    rank = dist.get_rank()
    if rank not in ep_ranks or len(set(ep_ranks)) != ep:
        raise ValueError('rank is not a unique member of its EP group')
    if not isinstance(tensors, (tuple, list)) or not tensors:
        raise ValueError('expert parameter groups required')
    local = len(perm) // ep
    specs, storage_ranges, device = [], [], None
    for group in tensors:
        if not isinstance(group, (tuple, list)) or len(group) != local:
            raise ValueError('each parameter group must contain one tensor per local slot')
        spec = None
        for p in group:
            if (not isinstance(p, torch.Tensor) or not p.is_contiguous() or p.numel() == 0
                    or p.grad is not None or p.layout != torch.strided
                    or p.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError('expert tensors must be nonempty contiguous and have no gradient')
            actual = (tuple(p.shape), str(p.dtype), p.device.type)
            if spec is None:
                spec = actual
            if actual != spec:
                raise ValueError('local expert tensors must have identical shape, dtype and device type')
            if device is None:
                device = p.device
            storage = p.untyped_storage()
            begin, end = storage.data_ptr(), storage.data_ptr() + storage.nbytes()
            if p.device != device or any(begin < other_end and other_begin < end
                                         for other_begin, other_end in storage_ranges):
                raise ValueError('expert tensors must have a consistent device and no shared storage')
            storage_ranges.append((begin, end))
        specs.append(spec)
    backend = str(dist.get_backend(ep_group)).lower()
    if (device.type, backend) not in (('cpu', 'gloo'), ('cuda', 'nccl')):
        raise ValueError('supported combinations are CPU/Gloo and CUDA/NCCL')
    return {'rank': rank, 'layer': layer_name, 'ep_ranks': ep_ranks, 'ep': ep,
            'digest': placement_digest(perm, ep_size=ep), 'specs': specs, 'backend': backend}


def _world_preflight(layer_name, tensors, new_to_old, ep_group):
    if not dist.is_initialized():
        raise ValueError('initialized WORLD process group required')
    try:
        meta = _local_preflight(layer_name, tensors, new_to_old, ep_group)
        error = None
    except Exception as exc:
        meta, error = None, f'{type(exc).__name__}: {exc}'
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, {'error': error, 'meta': meta})
    failures = [(i, x['error']) for i, x in enumerate(reports) if x['error'] is not None]
    if failures:
        raise ValueError(f'expert placement preflight failed: {failures}')
    metas = [x['meta'] for x in reports]
    expected = metas[0]
    for rank, m in enumerate(metas):
        if (m['rank'] != rank or any(m[k] != expected[k] for k in ('layer', 'ep', 'digest', 'specs', 'backend'))
                or len(m['ep_ranks']) != m['ep']):
            raise ValueError('expert placement metadata differs across WORLD')
        group = m['ep_ranks']
        if any(r < 0 or r >= len(metas) or metas[r]['ep_ranks'] != group for r in group):
            raise ValueError('inconsistent EP group membership')
    return meta


@torch.no_grad()
def redistribute_experts(layer_name: str, tensors: Sequence[Sequence[torch.Tensor]],
                         new_to_old: Sequence[int], *, ep_group) -> dict:
    """Redistribute one layer's materialized expert tensors within each EP group.

    Returns an audit record only after all parameter groups finish. The caller
    is responsible for a WORLD-coordinated abort on any exception and for
    forbidding native checkpoint/resume until placement metadata is supported.
    """
    meta = _world_preflight(layer_name, tensors, new_to_old, ep_group)
    perm = tuple(new_to_old)
    ep, rank = meta['ep'], meta['ep_ranks'].index(meta['rank'])
    local = len(perm) // ep
    inverse = [0] * len(perm)
    for physical, semantic in enumerate(perm):
        inverse[semantic] = physical
    send_ids = [[semantic for semantic in range(rank * local, (rank + 1) * local)
                 if inverse[semantic] // local == dst] for dst in range(ep)]
    receive_ids = [[semantic for semantic in range(src * local, (src + 1) * local)
                    if inverse[semantic] // local == rank] for src in range(ep)]
    send_sizes, recv_sizes = list(map(len, send_ids)), list(map(len, receive_ids))
    send_flat = [s % local for group in send_ids for s in group]
    recv_slots = [inverse[s] % local for group in receive_ids for s in group]
    if len(send_flat) != local or sorted(recv_slots) != list(range(local)):
        raise AssertionError('internal migration plan is not a bijection')
    for group in tensors:
        # Allocate the WORLD status scalar before the large staging buffers so
        # an ordinary rank-local allocation error can be communicated before
        # any EP rank enters all_to_all. A poisoned CUDA context or process
        # death still requires the external job supervisor and timeout.
        failure = torch.zeros(1, dtype=torch.int32, device=group[0].device)
        send, receive, error = None, None, None
        try:
            send = torch.stack([group[i].detach() for i in send_flat])
            receive = torch.empty_like(send)
            if group[0].device.type == 'cuda':
                torch.cuda.synchronize(group[0].device)
        except Exception as exc:
            error = exc
            failure.fill_(1)
        dist.all_reduce(failure, op=dist.ReduceOp.MAX)
        if failure.item():
            raise RuntimeError(f'expert placement staging allocation failed on WORLD: {error}')
        dist.all_to_all_single(receive, send, output_split_sizes=recv_sizes,
                               input_split_sizes=send_sizes, group=ep_group)
        for slot, source in zip(recv_slots, receive.unbind(0), strict=True):
            group[slot].copy_(source)
        del send, receive
    if tensors[0][0].device.type == 'cuda':
        torch.cuda.synchronize(tensors[0][0].device)
    return {'layer': layer_name, 'permutation_sha256': meta['digest'],
            'ep_ranks': meta['ep_ranks'], 'local_experts': local, 'parameter_groups': len(tensors)}
