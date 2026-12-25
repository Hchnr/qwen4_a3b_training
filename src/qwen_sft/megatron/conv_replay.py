"""Reuse FLA convolution preactivation between checkpoint replay and backward."""

from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

_ATTRIBUTE = "_qwen_conv_preact"


def reuse_conv_preactivation():
    from megatron.core.activation_policy.recompute import checkpointing
    from .conv_kernel import cached_conv_fwd_kernel

    return _reuse(
        import_module("fla.modules.causal_conv1d.ops"),
        checkpointing.is_activation_recomputing,
        cached_conv_fwd_kernel,
    )


@contextmanager
def _reuse(ops, recomputing, kernel):
    native_kernel = ops.causal_conv1d_fwd_kernel
    native_fwd = ops.causal_conv1d_fwd
    pending = {}

    class SaveKernel:
        def __getitem__(self, grid):
            def launch(**kw):
                x = kw["x"]
                if not (
                    recomputing() and x.is_cuda and x.dtype == torch.bfloat16
                    and kw["ACTIVATION"] == "silu" and kw["weight"] is not None
                    and kw["initial_state"] is None and kw["residual"] is None
                    and kw["bias"] is None
                ):
                    return native_kernel[grid](**kw)
                if hasattr(x, _ATTRIBUTE):
                    raise RuntimeError("Unconsumed convolution preactivation")
                pre = torch.empty_like(kw["y"])
                setattr(x, _ATTRIBUTE, (pre, kw["weight"], kw["cu_seqlens"]))
                pending[id(x)] = x
                return kernel[grid](**kw, preact=pre)
            return launch

    def forward(*args, **kw):
        x = kw["x"]
        saved = getattr(x, _ATTRIBUTE, None)
        if saved is None:
            return native_fwd(*args, **kw)
        if not (
            kw["activation"] is None and kw["weight"] is saved[1]
            and kw["cu_seqlens"] is saved[2] and kw["initial_state"] is None
            and kw["residual"] is None and not kw["output_final_state"]
        ):
            raise RuntimeError("Convolution backward does not match cached preactivation")
        delattr(x, _ATTRIBUTE)
        del pending[id(x)]
        return saved[0], None

    try:
        with (
            patch.object(ops, "causal_conv1d_fwd_kernel", SaveKernel()),
            patch.object(ops, "causal_conv1d_fwd", forward),
        ):
            yield
            if pending:
                raise RuntimeError("Incomplete convolution checkpoint replay")
    finally:
        for x in pending.values():
            delattr(x, _ATTRIBUTE)
