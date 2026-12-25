from types import SimpleNamespace

import torch

from qwen_sft.megatron.moe_tail import _replay


def test_replay_uses_current_permutation_for_backward():
    class M:
        def dispatch(self, x):
            return x

        def combine(self, x, h):
            return d.hybrid_ep_combine(x, h, None, None, True)

    class Op:
        @staticmethod
        def backward(ctx, g):
            return g[ctx.handle.argsort()], None, None, None, None

    class Matmul(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            out = x.new_full((len(x), w.shape[1]), float("nan"))
            te.general_grouped_gemm_for_grouped_tensor(
                x, w, out, layout="TN", bias=None
            )
            return out

        @staticmethod
        def backward(ctx, g):
            x, w = ctx.saved_tensors
            return g @ w.T, x.T @ g

    class FC2:
        def forward(self, x, w):
            return Matmul.apply(x, w)

    te = SimpleNamespace(
        general_grouped_gemm_for_grouped_tensor=lambda x, w, out, **kw: out.copy_(x @ w)
    )
    d = SimpleNamespace(_HybridEPManager=M, hybrid_ep_combine=lambda x, h, *a: x[h])
    ck = SimpleNamespace(
        is_checkpointing=lambda: True, is_activation_recomputing=torch.is_grad_enabled
    )
    with _replay(d, Op, ck, te, FC2):
        for _ in range(4):
            m = M()
            x = torch.randn(12, 8, requires_grad=True)
            w = torch.randn(8, 16, requires_grad=True)
            h = torch.randperm(12)
            p = torch.randperm(12)
            ref = (x @ w)[h]
            with torch.no_grad():
                m.combine(FC2().forward(m.dispatch(x), w), h).zero_()
            y = m.combine(FC2().forward(m.dispatch(x[p]), w), p.argsort()[h])
            torch.testing.assert_close(y, ref)
            g = torch.randn_like(y)
            torch.testing.assert_close(
                torch.autograd.grad(y, (x, w), g), torch.autograd.grad(ref, (x, w), g)
            )
