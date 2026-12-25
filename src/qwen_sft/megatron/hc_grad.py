"""Single-read four-stream HC RMSNorm with fused gradient accumulation."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from qwen_sft.megatron.hc_write import _round


@triton.jit
def _single_read(
    x_ptr,
    weight_ptr,
    rstd_ptr,
    output_ptr,
    rows_count,
    eps,
    GROUPS: tl.constexpr,
    CHANNELS: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    width: tl.constexpr = GROUPS * CHANNELS
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    group = tl.program_id(1)
    base = rows[:, None] * width + group * CHANNELS
    square = tl.full((BM, BC), 0.0, tl.float32)
    inputs = ()
    for j in tl.static_range(0, CHANNELS, BC):
        cols = j + tl.arange(0, BC)
        vals = tl.load(
            x_ptr + base + cols[None, :], mask=rows[:, None] < rows_count, other=0.0
        ).to(tl.float32)
        inputs += (vals,)
        square += vals * vals
    inv = tl.rsqrt(tl.sum(square, axis=1) / CHANNELS + eps)
    tl.store(rstd_ptr + rows * GROUPS + group, inv, mask=rows < rows_count)
    for i in tl.static_range(CHANNELS // BC):
        cols = i * BC + tl.arange(0, BC)
        gain = tl.load(weight_ptr + group * CHANNELS + cols).to(tl.float32) + 1.0
        tl.store(
            output_ptr + base + cols[None, :],
            inputs[i] * inv[:, None] * gain[None, :],
            mask=rows[:, None] < rows_count,
        )


@triton.jit
def _hc_grad(X, W, R, A, B, D, Y, P, N: tl.constexpr, PARTS: tl.constexpr):
    part = tl.program_id(0)
    group = tl.program_id(1)
    col = group * 2048 + tl.arange(0, 2048)
    gain = tl.load(W + col).to(tl.float32) + 1.0
    dw = tl.full((2048,), 0.0, tl.float32)
    chunk = tl.cdiv(N, PARTS)
    for row in range(part * chunk, tl.minimum(N, (part + 1) * chunk)):
        off = row * 8192 + col
        x = tl.load(X + off).to(tl.float32)
        dy = _round(tl.load(A + off).to(tl.float32) + tl.load(B + off).to(tl.float32))
        skip = tl.load(D + off).to(tl.float32)
        inv = tl.load(R + row * 4 + group)
        z = x * inv
        g = dy * gain
        proj = tl.sum(g * z, 0) * (1.0 / 2048)
        dx = _round(inv * (g - z * proj))
        tl.store(Y + off, dx + skip)
        dw += dy * z
    tl.store(P + part * 8192 + col, dw)


class SplitNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        from megatron.bridge.models.qwen.qwen4_exp.modeling import norms

        # Keep the pinned 8 x 128 reduction order, retaining the 16 input
        # tiles until the inverse RMS is available instead of loading twice.
        n = x.numel() // 8192
        z = torch.empty_like(x)
        inv = x.new_empty((n, 4), dtype=torch.float32)
        _single_read[(triton.cdiv(n, 8), 4)](
            x,
            w,
            inv,
            z,
            n,
            eps,
            GROUPS=4,
            CHANNELS=2048,
            BM=8,
            BC=128,
            num_warps=8,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, w, inv)
        ctx.workspace_bytes = norms._WORKSPACE_BYTES
        return z, z.view_as(z), x.view_as(x)

    @staticmethod
    def backward(ctx, a, b, d):
        from megatron.bridge.models.qwen.qwen4_exp.modeling import norms

        x, w, r = ctx.saved_tensors
        n = x.numel() // 8192
        parts = norms._backward_partitions(
            n,
            8192,
            4,
            ctx.workspace_bytes,
            torch.cuda.get_device_properties(x.device).multi_processor_count,
        )
        dx = torch.empty_like(x)
        dw = torch.empty_like(w)
        p = x.new_empty((parts, 8192), dtype=torch.float32)
        _hc_grad[(parts, 4)](
            x,
            w,
            r,
            a.contiguous(),
            b.contiguous(),
            d.contiguous(),
            dx,
            p,
            n,
            parts,
            num_warps=8,
            enable_fp_fusion=False,
        )
        norms._grouped_rmsnorm_dw_kernel[(32,)](
            p, dw, parts, 8192, BLOCK=256, num_warps=8, enable_fp_fusion=False
        )
        return dx, dw, None


@contextmanager
def patch_hc_grad(module):
    from megatron.core.transformer.hyper_connection import (
        HyperConnectionResidualConnection as Connection,
    )
    from megatron.core.typed_torch import apply_module
    from .hyper_connections import _joint_projection

    hc = module.GatedResidualHyperConnection
    native = hc.forward
    read = Connection._read_from_owner

    def eligible(owner, x):
        return (
            isinstance(owner, hc)
            and owner.block_inject_weight is not None
            and owner.rank == 256
            and owner.n == 4
            and owner.hidden_size == 2048
            and x.is_cuda
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
            and x.shape[-1] == 8192
            and x.numel() > 0
            and owner.hc_norm.weight.is_contiguous()
        )

    def read_from_owner(self, hidden_states, execution_context, *, checkpoint_fn):
        # Select the existing four-output contract so the skip gradient flows
        # through SplitNorm instead of a separate autograd accumulation.
        owner = execution_context.owner
        if (
            self.use_input_residual
            and checkpoint_fn is None
            and eligible(owner, hidden_states)
        ):
            branch, h_res, post, residual = apply_module(owner)(
                hidden_states, return_residual=True
            )
            return branch, (residual, h_res, post)
        return read(self, hidden_states, execution_context, checkpoint_fn=checkpoint_fn)

    def forward(
        self,
        hidden_states,
        mhc_recompute_manager=None,
        return_residual=False,
        *,
        checkpoint_fn=None,
    ):
        if (
            not return_residual
            or mhc_recompute_manager is not None
            or checkpoint_fn is not None
            or not eligible(self, hidden_states)
        ):
            return native(
                self,
                hidden_states,
                mhc_recompute_manager,
                return_residual,
                checkpoint_fn=checkpoint_fn,
            )
        a, b, res = SplitNorm.apply(hidden_states, self.hc_norm.weight, self.norm_eps)
        down, logits = _joint_projection(
            a, self.input_mix_weight_down.weight, self.block_inject_weight.weight, owner=self
        )
        up = self.input_mix_weight_up(module.activate_residual_gate(down, self.n))
        return (
            module.mix_residual_streams(up, b, self.n),
            hidden_states.new_empty(0),
            2.0 * torch.sigmoid(logits / self.n),
            res,
        )

    with (
        patch.object(Connection, "_read_from_owner", read_from_owner),
        patch.object(hc, "forward", forward),
    ):
        yield
