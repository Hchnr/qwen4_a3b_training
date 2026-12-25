"""Replay small HC projections while computing their complete current gradients."""

from contextlib import contextmanager
from unittest.mock import patch

import torch


class ReplayProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, down, gate, projected, logits):
        ctx.save_for_backward(x, down, gate)
        return projected, logits

    @staticmethod
    def backward(ctx, da, db):
        x, down, gate = ctx.saved_tensors
        # Match the padded joint linear's BF16 gradient and GEMM shapes.
        g = torch.cat((da, db, torch.zeros_like(db)), dim=-1).reshape(-1, 264)
        w = torch.cat((down, gate, torch.zeros_like(gate)))
        dx = (g @ w).view_as(x)
        dw = g.T @ x.reshape(-1, 8192)
        return dx, dw[:256].contiguous(), dw[256:260].contiguous(), None, None


@contextmanager
def _replay(module, checkpoint):
    reference = module._joint_projection
    saved = {}

    def joint(x, down, gate, *, owner=None):
        if owner is None:
            raise RuntimeError("HC projection replay requires a layer owner")
        if checkpoint.is_activation_recomputing():
            if owner not in saved:
                raise RuntimeError("Missing HC projection for replay")
            a, b = saved.pop(owner)
            return ReplayProjection.apply(x, down, gate, a, b)
        result = reference(x, down, gate, owner=owner)
        if checkpoint.is_checkpointing():
            if owner in saved:
                raise RuntimeError("Unconsumed HC projection")
            saved[owner] = tuple(t.detach() for t in result)
        return result

    with patch.object(module, "_joint_projection", joint):
        yield
        if saved:
            raise RuntimeError("Incomplete HC projection replay")


def replay_joint_projection():
    from megatron.core.activation_policy.recompute import checkpointing
    from . import hyper_connections

    return _replay(hyper_connections, checkpointing)
