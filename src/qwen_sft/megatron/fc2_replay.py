"""Reuse BF16 MLP down projections across Megatron activation replay."""

from contextvars import ContextVar
from functools import partial
from unittest.mock import patch

import torch

# Set only during one checkpoint's forward or replay. Each checkpoint invocation
# captures its own cache, even when several microbatches are in flight.
checkpoint_values = ContextVar("qwen35_projection_checkpoint", default=None)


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
    cache = checkpoint_values.get()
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
    layers = model.language_model.decoder.layers
    projections = {
        name: module for name, module in model.language_model.decoder.named_modules() if name.endswith(".mlp.linear_fc2")
    }
    expected = len(layers) // 2
    if len(projections) != expected:
        raise ValueError(f"FC2 replay expected {expected} dense Qwen down projections, found {len(projections)}")
    cfg = model.language_model.config
    hidden = cfg.hidden_size
    ffn_hidden = getattr(cfg, "ffn_hidden_size", getattr(cfg, "intermediate_size", None))
    if ffn_hidden is None:
        raise ValueError("FC2 replay could not infer the dense Qwen FFN width")
    for name, module in projections.items():
        if module.weight.shape != (hidden, ffn_hidden):
            raise ValueError(f"FC2 replay expected a TP1 ({hidden}, {ffn_hidden}) weight at {name}, got {module.weight.shape}")
        # TE sets an ordinary empty tensor on bias=False. A vector bias, even
        # if frozen, changes the projection and is outside the replay contract.
        bias = module.bias
        te_placeholder = (
            getattr(module, "use_bias", None) is False and type(bias) is torch.Tensor
            and bias.numel() == 0 and not bias.requires_grad
        )
        if bias is not None and not te_placeholder:
            raise ValueError(f"FC2 replay requires a bias-free down projection at {name}")
    for module in projections.values():
        module.forward = partial(_fc2_forward, module, module.forward)
    return models


def _scoped_checkpoint(native, fn, *args, **kwargs):
    cache = {}

    def run(*inputs):
        token = checkpoint_values.set(cache)
        try:
            return fn(*inputs)
        finally:
            checkpoint_values.reset(token)

    return native(run, *args, **kwargs)


def projection_checkpoint_cache():
    from megatron.core.activation_policy.recompute import recompute

    return patch.object(
        recompute, "precision_aware_checkpoint", partial(_scoped_checkpoint, recompute.precision_aware_checkpoint),
    )


# Existing FC2 callers use the same per-invocation scope.
fc2_checkpoint_cache = projection_checkpoint_cache
