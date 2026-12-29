"""WORLD-synchronous fail-closed finite-norm gate before CPU bucket updates."""
import math

import torch
import torch.distributed as dist


def require_finite_global_norm(norm):
    if not dist.is_initialized():
        raise RuntimeError('bounded CPU optimizer requires an initialized WORLD group')
    try:
        finite = math.isfinite(float(norm))
    except (TypeError, ValueError, RuntimeError):
        finite = False
    backend = str(dist.get_backend(dist.group.WORLD))
    device = torch.device('cuda', torch.cuda.current_device()) if 'nccl' in backend else torch.device('cpu')
    invalid = torch.tensor(int(not finite), dtype=torch.int32, device=device)
    dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
    if invalid.item():
        raise RuntimeError('non-finite global gradient norm; no optimizer bucket was updated')
    return norm
