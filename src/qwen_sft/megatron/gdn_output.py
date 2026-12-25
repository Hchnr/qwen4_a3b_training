"""Qwen4 packed GDN output. One CTA handles all 32 value heads of a token."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from qwen_sft.megatron.hc_write import _round


@triton.jit
def _sig_norm(
    X,
    G,
    W,
    Y,
    R,
    DY,
    DX,
    DG,
    DW,
    GS: tl.constexpr,
    EPS: tl.constexpr,
    CENTER: tl.constexpr,
    BWD: tl.constexpr,
):
    token = tl.program_id(0)
    h = tl.arange(0, 32)
    j = tl.arange(0, 128)
    i = h[:, None] * 128 + j[None, :]
    off = token * 4096 + i
    x = tl.load(X + off).to(tl.float32)
    g = tl.load(G + token * GS + i).to(tl.float32)
    w = tl.load(W + j).to(tl.float32)
    if CENTER:
        w += 1.0
    if BWD:
        inv = tl.load(R + token * 32 + h)
    else:
        inv = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 128) + EPS)
        tl.store(R + token * 32 + h, inv)
    unit = x * inv[:, None]
    norm = _round(unit * w[None, :])
    s = tl.sigmoid(g)
    if BWD:
        dy = tl.load(DY + off).to(tl.float32)
        dn = _round(dy * s)
        du = dn * w[None, :]
        correction = tl.sum(du * unit, axis=1) * (1.0 / 128)
        tl.store(DX + off, (du - unit * correction[:, None]) * inv[:, None])
        tl.store(DG + off, dy * norm * (s * (1.0 - s)))
        tl.store(DW + token * 128 + j, tl.sum(unit * dn, axis=0))
    else:
        tl.store(Y + off, norm * s)


class SigNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, center):
        count = x.numel() // 4096
        y = torch.empty_like(x)
        r = x.new_empty((count, 32), dtype=torch.float32)
        _sig_norm[(count,)](
            x,
            gate,
            weight,
            y,
            r,
            None,
            None,
            None,
            None,
            gate.stride(1),
            eps,
            center,
            False,
        )
        ctx.save_for_backward(x, gate, weight, r)
        ctx.center = center
        return y.view(-1, 128)

    @staticmethod
    def backward(ctx, grad):
        x, gate, weight, r = ctx.saved_tensors
        dx = torch.empty_like(x)
        dg = torch.empty_like(gate, memory_format=torch.contiguous_format)
        dw = x.new_empty((r.shape[0], 128), dtype=torch.float32)
        _sig_norm[(r.shape[0],)](
            x,
            gate,
            weight,
            None,
            r,
            grad.contiguous(),
            dx,
            dg,
            dw,
            gate.stride(1),
            0.0,
            ctx.center,
            True,
        )
        return dx, dg, dw.sum(0).to(weight.dtype), None, None


@contextmanager
def fused_gdn_output():
    """Use the packed BF16 fast path only for Qwen4's sigmoid output gate."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import (
        Qwen4ExpGatedDeltaNet,
    )
    from transformer_engine.pytorch import RMSNorm

    native = Qwen4ExpGatedDeltaNet._apply_gated_norm

    def apply(self, x, gate):
        norm = self.out_norm
        if (
            self.config.linear_attention_output_gate_activation == "sigmoid"
            and isinstance(norm, RMSNorm)
            and x.is_cuda
            and x.ndim == 4
            and x.shape[0] == 1
            and x.shape[-2:] == (32, 128)
            and x.numel() > 0
            and x.is_contiguous()
            and x.dtype == gate.dtype == norm.weight.dtype == torch.bfloat16
            and gate.device == x.device == norm.weight.device
            and gate.shape == x.shape
            and gate.stride()[-2:] == (128, 1)
            and norm.weight.shape == (128,)
            and norm.weight.is_contiguous()
        ):
            return SigNorm.apply(
                x, gate, norm.weight, norm.eps, norm.zero_centered_gamma
            )
        return native(self, x, gate)

    with patch.object(Qwen4ExpGatedDeltaNet, "_apply_gated_norm", apply):
        yield
