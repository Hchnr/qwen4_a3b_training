"""Distribute whole images across the local DP group for Qwen3.5 vision only."""

import math
import os
from functools import partial

import torch
import torch.distributed as dist


def image_destinations(grids):
    """Keep images on their owners up to the mean, then LPT-place overflow images."""
    sizes = [[math.prod(shape) for shape in grid] for grid in grids]
    world = len(sizes)
    total = sum(map(sum, sizes))
    loads = [0] * world
    destinations = [[owner] * len(items) for owner, items in enumerate(sizes)]
    overflow = []
    for owner, items in enumerate(sizes):
        for index, size in enumerate(items):
            if (loads[owner] + size) * world <= total:
                loads[owner] += size
            else:
                overflow.append((size, owner, index))

    for size, owner, index in sorted(overflow, key=lambda item: -item[0]):
        rank = min(range(world), key=lambda r: (loads[r], r != owner, r))
        loads[rank] += size
        destinations[owner][index] = rank

    if min(loads) == 0 or max(loads) >= max(map(sum, sizes)):
        return None
    return destinations


def _exchange(x, send, receive, group):
    out = x.new_empty((sum(receive), *x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), output_split_sizes=receive, input_split_sizes=send, group=group)
    return out


def _spill_all_gather(x, counts, group, pieces_to_send=None):
    """Route destination-ordered rows, gathering only rows leaving each source."""
    rank = dist.get_rank(group)
    capacity = max(sum(row) - row[source] for source, row in enumerate(counts))
    if capacity == 0:
        return x
    if pieces_to_send is None:
        pieces_to_send = enumerate(x.split(counts[rank], dim=0))
    payload = x.new_empty((capacity, *x.shape[1:]))
    kept = []
    offset = 0
    for dst, chunk in pieces_to_send:
        if dst == rank:
            kept.append(chunk)
        elif chunk.shape[0]:
            payload.narrow(0, offset, chunk.shape[0]).copy_(chunk)
            offset += chunk.shape[0]
    payload[offset:].zero_()
    gathered = x.new_empty((len(counts) * capacity, *x.shape[1:]))
    dist.all_gather_into_tensor(gathered, payload, group=group)
    del payload
    # Only the source's self rows are absent from its gathered payload.
    # Reproduce all_to_all_single's source-rank ordering, including self.
    pieces = []
    for source, row in enumerate(counts):
        if source == rank:
            pieces.extend(kept)
        elif row[rank]:
            start = sum(row[:rank]) - (row[source] if source < rank else 0)
            pieces.append(gathered.narrow(0, source * capacity + start, row[rank]))
    return torch.cat(pieces, dim=0) if pieces else x[:0]


class _ReturnSpillEmbeddings(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, counts, group):
        ctx.counts, ctx.group = counts, group
        return _spill_all_gather(x, counts, group)

    @staticmethod
    def backward(ctx, grad):
        return _spill_all_gather(grad, tuple(zip(*ctx.counts)), ctx.group), None, None


class _ReturnEmbeddings(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, send, receive, group):
        ctx.send, ctx.receive, ctx.group = send, receive, group
        return _exchange(x, send, receive, group)

    @staticmethod
    def backward(ctx, grad):
        return _exchange(grad, ctx.receive, ctx.send, ctx.group), None, None, None


def balanced_vision_forward(native, group, cpu_group, merge, hidden_states, grid_thw, *, spill_all_gather=False, **kwargs):
    from .vision_grid import copy_vision_grid, host_vision_grid

    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    # A native empty-image dummy still enters this wrapper. Every rank must
    # make the same branch decision before forwarding or issuing NCCL work.
    local = None
    if hidden_states is not None and not hidden_states.requires_grad and grid_thw.numel():
        host = host_vision_grid(grid_thw)
        local = (host if host is not None else grid_thw.detach().cpu()).tolist()
        if (any(min(t, h, w) <= 0 or h % merge or w % merge for t, h, w in local)
                or sum(map(math.prod, local)) != hidden_states.shape[0]):
            local = None
    grids = [None] * world
    dist.all_gather_object(grids, local, group=cpu_group)
    destinations = image_destinations(grids) if all(grids) else None
    if destinations is None:
        return native(hidden_states=hidden_states, grid_thw=grid_thw, **kwargs)

    # all_to_all_single preserves sender order and local order within each
    # peer. The receiver's grid follows precisely that same sequence.
    local_sizes = [math.prod(shape) for shape in local]
    order = sorted(range(len(local)), key=destinations[rank].__getitem__)
    chunks = hidden_states.split(local_sizes)
    send_sizes = [0] * world
    for i, target in enumerate(destinations[rank]):
        send_sizes[target] += local_sizes[i]
    new_grid = []
    recv_sizes = []
    for source, grid in enumerate(grids):
        assigned = [shape for shape, target in zip(grid, destinations[source], strict=True) if target == rank]
        recv_sizes.append(sum(map(math.prod, assigned)))
        new_grid.extend(assigned)
    if spill_all_gather:
        # All ranks already have these grids for the unchanged image assignment.
        patch_counts = [[0] * world for _ in range(world)]
        for source, grid in enumerate(grids):
            for shape, target in zip(grid, destinations[source], strict=True):
                patch_counts[source][target] += math.prod(shape)
        # Each image is already a contiguous slice. Avoid concatenating local
        # images into a second full outgoing pixel buffer.
        incoming = _spill_all_gather(hidden_states, patch_counts, group,
                                    ((destinations[rank][i], chunks[i]) for i in order))
    else:
        outgoing = torch.cat([chunks[i] for i in order])
        incoming = _exchange(outgoing, send_sizes, recv_sizes, group)
        del outgoing
    del chunks
    device_grid = copy_vision_grid(torch.tensor(new_grid, dtype=grid_thw.dtype, device="cpu"), grid_thw.device)
    merged, deepstack = native(hidden_states=incoming, grid_thw=device_grid, **kwargs)

    # One differentiable exchange covers both primary and intermediate
    # merger outputs. Its backward routes each image's loss to its executor.
    features = (merged, *deepstack)
    shapes = [f.shape[1:] for f in features]
    flat = merged.flatten(1) if len(features) == 1 else torch.cat([f.flatten(1) for f in features], dim=1)
    unit = merge * merge
    if spill_all_gather:
        # Each executor returns merged tokens to the original image owners.
        embedding_counts = tuple(tuple(n // unit for n in row) for row in zip(*patch_counts))
        owner_embeddings = _ReturnSpillEmbeddings.apply(flat, embedding_counts, group)
    else:
        owner_embeddings = _ReturnEmbeddings.apply(
            flat, [n // unit for n in recv_sizes], [n // unit for n in send_sizes], group,
        )
    sorted_sizes = [local_sizes[i] // unit for i in order]
    chunks = owner_embeddings.split(sorted_sizes)
    undo = sorted(range(len(order)), key=order.__getitem__)
    restored = torch.cat([chunks[j] for j in undo])
    parts = restored.split([math.prod(shape) for shape in shapes], dim=1)
    merged, *deepstack = [p.reshape(-1, *shape) for p, shape in zip(parts, shapes, strict=True)]
    return merged, deepstack


def enable_balanced_vision(models, *, spill_all_gather=False):
    from megatron.core import parallel_state

    model, = models
    vision = model.vision_model
    group = model.pg_collection.dp
    cpu_group = parallel_state.get_data_parallel_group_gloo()
    if (dist.get_world_size(group) != 8 or os.environ.get("LOCAL_WORLD_SIZE") != "8"
            or dist.get_process_group_ranks(group) != dist.get_process_group_ranks(cpu_group)):
        raise ValueError("vision_balance requires one node with the same eight GPU and Gloo DP ranks")
    if vision.config.hidden_dropout or vision.config.attention_dropout:
        raise ValueError("vision_balance expects the deterministic native Qwen3.5 vision encoder")
    vision.forward = partial(balanced_vision_forward, vision.forward, group, cpu_group, vision.spatial_merge_size,
                             spill_all_gather=spill_all_gather)
    return models
