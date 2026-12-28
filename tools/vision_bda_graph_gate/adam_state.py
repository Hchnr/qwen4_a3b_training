"""Read the pinned TE exact master representation without changing its state."""

import torch
from metrics import local_tensor


def reconstruct_master(parameter, remainder):
    """Rebuild FP32 from BF16 weight and TE's signed low-word remainder."""
    parameter, remainder = local_tensor(parameter).detach(), local_tensor(remainder).detach()
    if parameter.dtype != torch.bfloat16 or remainder.dtype != torch.int16:
        raise ValueError("TE master requires BF16 weight and int16 remainder")
    if parameter.shape != remainder.shape or parameter.device != remainder.device:
        raise ValueError("TE master weight and remainder must have the same local layout")
    # TE d05e4b83 increments the stored BF16 high word when low bit 15 is set.
    high = parameter.view(torch.int16).int() - (remainder < 0).int()
    return ((high << 16) | (remainder.int() & 0xFFFF)).view(torch.float32)


def read_adam_state(parameter, state):
    """Return GPU/local state tensors and check their precisions, never mutate."""
    for key in ("master_param", "exp_avg", "exp_avg_sq"):
        if key not in state:
            raise ValueError(f"missing TE Adam state: {key}")
    weight = local_tensor(parameter).detach()
    master = reconstruct_master(parameter, state["master_param"])
    first, second = (local_tensor(state[key]).detach() for key in ("exp_avg", "exp_avg_sq"))
    if first.dtype != torch.float32 or second.dtype != torch.float32:
        raise ValueError("TE Adam moments must be FP32")
    if first.shape != weight.shape or second.shape != weight.shape:
        raise ValueError("TE Adam moments must match local BF16 weight shards")
    if first.device != weight.device or second.device != weight.device:
        raise ValueError("TE Adam moments must remain on the parameter device")
    return {"master_fp32": master, "exp_avg_fp32": first, "exp_avg_sq_fp32": second, "weight_bf16": weight}
