from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.moe_tail import _replay


@pytest.mark.parametrize("reuse_size", [False, True])
def test_replay_uses_current_permutation_for_backward(reuse_size):
    class M:
        moe_expert_rank_capacity_factor = None

        def dispatch(self, x, rank_capacity=None):
            assert rank_capacity == (
                len(x) if reuse_size and torch.is_grad_enabled() else None
            )
            self.tokens_per_expert = torch.tensor([4, 8])
            self.over_budget = torch.tensor([False])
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
    with _replay(d, Op, ck, te, FC2, reuse_size=reuse_size):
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


@pytest.mark.parametrize("overflow", [False, True])
def test_replay_rejects_invalid_dispatch(overflow):
    class M:
        moe_expert_rank_capacity_factor = None

        def dispatch(self, x, rank_capacity=None):
            mismatch = rank_capacity is not None and not overflow
            self.tokens_per_expert = torch.tensor([3, 9] if mismatch else [4, 8])
            self.over_budget = torch.tensor([overflow])
            return x

        def combine(self, x):
            return d.hybrid_ep_combine(x, None, None, None, True)

    d = SimpleNamespace(_HybridEPManager=M, hybrid_ep_combine=lambda x, *a: x)
    ck = SimpleNamespace(
        is_checkpointing=lambda: True, is_activation_recomputing=torch.is_grad_enabled
    )
    te = SimpleNamespace(general_grouped_gemm_for_grouped_tensor=None)
    fc2 = SimpleNamespace(forward=None)
    m = M()
    x = torch.ones(12, 2)
    with (
        pytest.raises(RuntimeError, match="HybridEP replay changed"),
        _replay(d, None, ck, te, fc2, reuse_size=True),
    ):
        with torch.no_grad():
            m.combine(m.dispatch(x))
        m.dispatch(x)
