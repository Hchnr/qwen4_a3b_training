"""Row packing for an FP32 host-owned Engram shard.

The EP transport still owns request order and returns IDs local to the owner.
Compute embedding forward and backward on the compact BF16 table before
accumulating gradients in FP32. Each optimizer step starts with a dense zeroed
owner gradient. Include that gradient in token normalization, global norm
and clipping before stepping the ordinary dense fused AdamW, even on a rank
with no requests. Unused rows can still have momentum and weight decay.

The host FP32 master is authoritative. Model checkpoints export its BF16 row
projection with the original EP offsets. An optimizer checkpoint also keeps
the FP32 master, AdamW moments and per-parameter step for that owner.
"""

import torch


@torch.no_grad()
def project_host_rows(master: torch.Tensor, requests: torch.Tensor):
    """Return unique owner IDs, request-order indices and their BF16 weights."""
    if master.device.type != "cpu" or master.ndim != 2 or master.dtype != torch.float32:
        raise ValueError("Engram master must be a two-dimensional CPU FP32 tensor")
    if requests.device.type != "cpu" or requests.dtype != torch.int64:
        raise ValueError("Engram requests must be CPU int64 IDs")
    owner_ids, inverse = requests.flatten().unique(sorted=True, return_inverse=True)
    weights = master.index_select(0, owner_ids).to(torch.bfloat16)
    return owner_ids, inverse.reshape(requests.shape), weights


@torch.no_grad()
def accumulate_host_row_grads(
    accumulated: torch.Tensor, owner_ids: torch.Tensor, row_grads: torch.Tensor,
) -> None:
    """Add BF16 gradients for the unique owner IDs returned by project_host_rows."""
    if accumulated.device.type != "cpu" or accumulated.ndim != 2 or accumulated.dtype != torch.float32:
        raise ValueError("Engram gradient accumulator must be a two-dimensional CPU FP32 tensor")
    if (
        owner_ids.device.type != "cpu"
        or owner_ids.ndim != 1
        or owner_ids.dtype != torch.int64
        or row_grads.device.type != "cpu"
        or row_grads.dtype != torch.bfloat16
        or row_grads.shape != (owner_ids.numel(), accumulated.shape[1])
    ):
        raise ValueError("Engram requires one compact CPU BF16 gradient row per owner ID")
    accumulated.index_add_(0, owner_ids, row_grads.float())
