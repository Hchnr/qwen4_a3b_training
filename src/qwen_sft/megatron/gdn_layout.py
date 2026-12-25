"""Pack Q/K/V and normalize 16 pairs of key and query heads for Qwen4 GDN."""

import torch
import triton
import triton.language as tl
from qwen_sft.megatron.hc_write import _round


@triton.jit
def _layout(X, Q, K, V, R, DQ, DK, DV, DX, BWD: tl.constexpr):
    t = tl.program_id(0)
    h = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = h[:, None] * 128 + j[None, :]
    dst = t * 4096 + 2 * h[:, None] * 128 + j[None, :]
    # Pair each 2048-column Q or K block with half the V block.
    # In backward sum repeated heads in BF16 before applying the L2 Jacobian.
    for i in tl.static_range(2):
        ptr = Q if i == 0 else K
        src = t * 8192 + i * 2048 + off
        ri = t * 32 + i * 16 + h
        if BWD:
            dp = DQ if i == 0 else DK
            y = tl.load(ptr + dst).to(tl.float32)
            inv = tl.load(R + ri)[:, None]
            dy = _round(
                tl.load(dp + dst).to(tl.float32)
                + tl.load(dp + dst + 128).to(tl.float32)
            )
            dx = dy * inv - tl.sum(dy * y, 1)[:, None] * y * inv
            tl.store(DX + src, dx)
            tl.store(DX + src + 4096, tl.load(DV + t * 4096 + i * 2048 + off))
        else:
            x = tl.load(X + src).to(tl.float32)
            inv = 1 / tl.sqrt(tl.sum(x * x, 1) + 1.0e-6)
            y = x * inv[:, None]
            tl.store(ptr + dst, y)
            tl.store(ptr + dst + 128, y)
            tl.store(R + ri, inv)
            tl.store(V + t * 4096 + i * 2048 + off, tl.load(X + src + 4096))


class PackedGDNLayout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and x.shape[-1] == 8192
            and x.numel()
            and x.is_contiguous()
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            raise ValueError("Expected contiguous CUDA BF16 [1, tokens, 8192]")
        n = x.shape[1]
        q, k, v = [x.new_empty((1, n, 32, 128)) for _ in range(3)]
        r = x.new_empty((n, 32), dtype=torch.float32)
        _layout[(n,)](x, q, k, v, r, None, None, None, None, False)
        ctx.save_for_backward(q, k, r)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        q, k, r = ctx.saved_tensors
        n = q.shape[1]
        dx = q.new_empty((1, n, 8192))
        _layout[(n,)](
            None,
            q,
            k,
            None,
            r,
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            dx,
            True,
        )
        return dx
