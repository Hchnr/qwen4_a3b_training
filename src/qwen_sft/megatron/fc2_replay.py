"""Reuse BF16 MLP down projections across Megatron activation replay."""

from contextvars import ContextVar
from functools import partial
from unittest.mock import patch

import torch

# Set only during one checkpoint's forward or replay. Each checkpoint invocation
# captures its own cache, even when several microbatches are in flight.
_CURRENT = ContextVar("qwen35_fc2_checkpoint", default=None)


class _ReplayDownProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, value):
        ctx.save_for_backward(x, weight)
        return value

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = dy @ weight
        dw = dy.reshape(-1, dy.size(-1)).T @ x.reshape(-1, x.size(-1))
        return dx, dw, None


@torch.compiler.disable
def _fc2_forward(module, native, x):
    cache = _CURRENT.get()
    if cache is None:
        return native(x)
    if not torch.is_grad_enabled():
        value, bias = native(x)
        if bias is not None or value.dtype != torch.bfloat16:
            raise RuntimeError("FC2 replay expects one BF16 projection and no output bias")
        cache[module] = value.detach()
        return value, bias
    if module not in cache:
        raise RuntimeError("MLP down projection has no value saved for this checkpoint replay")
    if x.dtype != torch.bfloat16 or module.weight.dtype != torch.bfloat16:
        raise RuntimeError("FC2 replay requires BF16 activations and BF16 weights")
    return _ReplayDownProjection.apply(x, module.weight, cache[module]), None


def configure_fc2_replay(models):
    model, = models
    projections = [
        module for name, module in model.language_model.decoder.named_modules() if name.endswith(".mlp.linear_fc2")
    ]
    if len(projections) != 32 or any(p.bias is not None or p.weight.shape != (4096, 12288) for p in projections):
        raise ValueError("FC2 replay requires the Qwen3.5-9B decoder with 32 bias-free TP1 down projections")
    for module in projections:
        module.forward = partial(_fc2_forward, module, module.forward)
    return models


def _scoped_checkpoint(native, fn, *args, **kwargs):
    cache = {}

    def run(*inputs):
        token = _CURRENT.set(cache)
        try:
            return fn(*inputs)
        finally:
            _CURRENT.reset(token)

    return native(run, *args, **kwargs)


def fc2_checkpoint_cache():
    from megatron.core.activation_policy.recompute import recompute

    return patch.object(
        recompute, "precision_aware_checkpoint", partial(_scoped_checkpoint, recompute.precision_aware_checkpoint),
    )
