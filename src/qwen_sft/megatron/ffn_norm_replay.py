"""Rebuild the normalized input of selected native BF16 TE projections for wgrad."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import torch


@dataclass
class _ProjectionCall:
    saved: bool = False


_active = ContextVar("qwen35_retained_ffn_norm", default=None)


@torch.compiler.disable
def _projection(native, *args, **kwargs):
    if not torch.is_grad_enabled():
        return native(*args, **kwargs)
    call = _ProjectionCall()
    token = _active.set(call)
    try:
        result = native(*args, **kwargs)
        if not call.saved:
            raise RuntimeError("Retained projection bypassed the pinned TE LayerNormLinear save path")
        return result
    finally:
        _active.reset(token)


def configure_projection_norm_replay(projection):
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

    if (type(projection) is not TELayerNormColumnParallelLinear or projection.normalization != "RMSNorm"
            or projection.tp_size != 1 or projection.use_bias):
        raise ValueError("Norm replay requires a bias-free native TE TP1 RMSNorm projection")
    projection.forward = partial(_projection, projection.forward)


def configure_retained_ffn_norm(layers):
    for layer in layers:
        configure_projection_norm_replay(layer.mlp.linear_fc1)


@contextmanager
def ffn_norm_replay():
    from transformer_engine.pytorch.module import layernorm_linear as te

    native_forward = te._LayerNormLinear.forward
    setup = te._layernorm_linear_setup_ctx
    restore = te.LayerNormLinearBwdArgs.setup_saved_tensors

    def forward(ctx, inp, ln_weight, ln_bias, weight, bias, fwd_args):
        if ctx is not None and _active.get() is not None:
            # LayerNormLinearBwdArgs is slotted. The autograd Function context
            # owns these two scalars and its ordinary native saved tensors.
            ctx._qwen35_norm_replay = (fwd_args.eps, fwd_args.fwd_ln_sm_margin)
        return native_forward(ctx, inp, ln_weight, ln_bias, weight, bias, fwd_args)

    def save_slots(bwd, fwd, outputs, attrs, tensors):
        values = setup(bwd, fwd, outputs, attrs, tensors)
        call = _active.get()
        if call is None:
            return values
        if (call.saved or fwd.fp8 or fwd.debug or fwd.backward_override is not None or fwd.cpu_offloading
                or fwd.activation_dtype != torch.bfloat16 or fwd.normalization != "RMSNorm"
                or fwd.sequence_parallel or fwd.fsdp_group is not None or fwd.ln_bias is not None
                or fwd.return_layernorm_output or fwd.return_layernorm_output_gathered or not fwd.weight_requires_grad):
            raise RuntimeError("Unexpected normalization or sharding mode in retained Qwen3.5 FFN")
        x, wt, param, bias, gamma, normalized, mu, rsigma = values
        if (normalized is None or gamma is None or normalized.dtype != torch.bfloat16 or x.dtype != normalized.dtype
                or gamma.dtype != x.dtype or x.numel() != normalized.numel() or gamma.numel() != x.shape[-1]
                or mu is not None or rsigma is None or normalized.untyped_storage()._cdata == x.untyped_storage()._cdata):
            raise RuntimeError("Expected separate native BF16 RMSNorm input/output, scale and inverse RMS save slots")
        # The native slots, including the input and scale, keep their FSDP lifetime.
        call.saved = True
        return x, wt, param, bias, gamma, None, mu, rsigma

    def restore_slots(bwd, ctx):
        restore(bwd, ctx)
        params = getattr(ctx, "_qwen35_norm_replay", None)
        if params is not None:
            eps, sm_margin = params
            # Match the native forward call, including the cast scale and
            # zero-centered gamma. RMSNorm backward still uses its original rsigma.
            with torch.no_grad():
                bwd.ln_out, _, _ = te.apply_normalization(
                    bwd.inputmat, None, bwd.ln_weight, None, eps, None, bwd.inputmat.dtype,
                    bwd.normalization, sm_margin, bwd.zero_centered_gamma,
                )

    with (
        patch.object(te._LayerNormLinear, "forward", staticmethod(forward)),
        patch.object(te, "_layernorm_linear_setup_ctx", save_slots),
        patch.object(te.LayerNormLinearBwdArgs, "setup_saved_tensors", restore_slots),
    ):
        yield
