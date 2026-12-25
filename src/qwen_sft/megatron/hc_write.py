"""Four-stream BF16 residual write with a single read of the incoming gradient."""
import torch
import triton
import triton.language as tl


@triton.jit
def _round(x):
    return tl.inline_asm_elementwise(
        "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; cvt.f32.bf16 $0, b; }",
        constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _write(R, G, X, Y, C: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, C)
    x = tl.load(X + row * C + col).to(tl.float32)
    for j in tl.static_range(4):
        pos = (row * 4 + j) * C + col
        g = tl.load(G + row * 4 + j).to(tl.float32)
        r = tl.load(R + pos).to(tl.float32)
        delta = _round(x * g)
        tl.store(Y + pos, r + delta)


@triton.jit
def _grad(D, G, X, DG, DX, C: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, C)
    x = tl.load(X + row * C + col).to(tl.float32)
    dx = tl.full((C,), 0.0, tl.float32)
    for j in tl.static_range(4):
        pos = (row * 4 + j) * C + col
        d = tl.load(D + pos).to(tl.float32)
        g = tl.load(G + row * 4 + j).to(tl.float32)
        dx += _round(d * g)
        dg = tl.sum(_round(d * x), 0)
        tl.store(DG + row * 4 + j, dg)
    tl.store(DX + row * C + col, dx)


class _Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, g, x):
        y = torch.empty_like(r)
        ctx.save_for_backward(g, x)
        _write[(x.numel() // 2048,)](r, g, x, y, 2048)
        return y

    @staticmethod
    def backward(ctx, d):
        g, x = ctx.saved_tensors
        dg, dx = torch.empty_like(g), torch.empty_like(x)
        _grad[(x.numel() // 2048,)](d.contiguous(), g, x, dg, dx, 2048)
        return d, dg, dx


def patch_write(HC):
    from unittest.mock import patch

    native = HC._inject

    def inject(r, g, x, bias, n):
        if (bias is None and r.numel() and r.device == g.device == x.device and n == 4
                and x.ndim == 3 and x.shape[-1] == 2048
                and g.shape == (*x.shape[:-1], 4) and r.shape == (*x.shape[:-1], 8192)
                and all(t.dtype == torch.bfloat16 and t.is_cuda and t.is_contiguous() for t in (r, g, x))
                and torch.cuda.get_device_capability(r.device)[0] >= 9):
            return _Write.apply(r, g, x)
        return native(r, g, x, bias, n)
    return patch.object(HC, "_inject", staticmethod(inject))
