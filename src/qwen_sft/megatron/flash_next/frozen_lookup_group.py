"""Optional isolated frozen-table collectives; WORLD remains the owner/DCP mesh.

All WORLD ranks must call this once, in the same global process-group creation
order, before any rank starts the corresponding model's frozen table lookups.
The group is process-lifetime state and must be rebuilt on every restart.
"""

import torch
import torch.distributed as dist


def install_frozen_engram_lookup_group(embedding, *, enabled=False):
    """Collectively preflight and optionally allocate one same-membership group.

    WORLD metadata is exchanged before ``new_group`` so mismatched options or
    model geometry fail on all ranks without creating a communicator. The
    caller remains responsible for a common ordering relative to all *other*
    group creation calls; this helper cannot coordinate divergent external
    schedules or recover from a rank/process/backend failure in ``new_group``.
    """
    if not dist.is_initialized():
        raise RuntimeError('frozen Engram group requires initialized WORLD')
    rank, size = dist.get_rank(), dist.get_world_size()
    error = None
    info = None
    try:
        if type(enabled) is not bool:
            raise ValueError('dedicated frozen Engram group option must be boolean')
        if hasattr(embedding, '_qwen_sft_frozen_lookup_group'):
            raise ValueError('dedicated frozen Engram group is already installed')
        if enabled:
            if (not getattr(embedding, '_qwen_sft_frozen_engram', False)
                    or embedding.weight.requires_grad):
                raise ValueError('dedicated Engram group requires a frozen table')
            if (embedding.ep_group is not dist.group.WORLD
                    or embedding.sharding_group is not dist.group.WORLD
                    or embedding.ep_size != size or embedding.ep_rank != rank):
                raise ValueError('dedicated Engram group requires WORLD row ownership')
            rows, width = int(embedding.local_num_embeddings), int(embedding.embedding_dim)
            total = int(embedding.global_num_embeddings)
            if rows <= 0 or width <= 0 or total != size * rows:
                raise ValueError('dedicated Engram group requires equal nonempty row shards')
            if tuple(embedding.weight.shape) != (rows, width):
                raise ValueError('dedicated Engram group local shard shape differs')
            if embedding.weight.dtype != torch.bfloat16:
                raise ValueError('dedicated frozen Engram group requires BF16 rows')
            info = (rows, width, total, str(embedding.weight.dtype), str(dist.get_backend()))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    reports = [None] * size
    dist.all_gather_object(reports, (enabled, info, error))
    if any(report[2] is not None for report in reports):
        raise RuntimeError(f'frozen Engram group preflight failed: {reports}')
    if any(report[0] != reports[0][0] for report in reports):
        raise RuntimeError('dedicated frozen Engram group option differs across WORLD ranks')
    if enabled and any(report[1] != reports[0][1] for report in reports):
        raise RuntimeError('dedicated frozen Engram group metadata differs across WORLD ranks')
    if not enabled:
        return None
    group = dist.new_group(ranks=list(range(size)), backend=dist.get_backend())
    if group is dist.group.WORLD or dist.get_process_group_ranks(group) != list(range(size)):
        raise RuntimeError('dedicated frozen Engram lookup group has incorrect membership')
    embedding._qwen_sft_frozen_lookup_group = group
    return group
