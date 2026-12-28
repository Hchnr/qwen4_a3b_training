"""Compare the pinned FLA recompute path with the cached trajectory."""

from importlib import import_module
from unittest.mock import patch

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdn_state_gradients():
    pytest.importorskip("fla")
    from megatron.core.activation_policy.recompute import checkpointing
    from qwen_sft.megatron.gdn_state import reuse_gdn_state

    chunk = import_module("fla.ops.gated_delta_rule.chunk")
    torch.manual_seed(95)
    cu = torch.tensor([0, 67, 193], device="cuda", dtype=torch.long)
    q, k, v = (
        torch.randn(
            1, 193, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for _ in range(3)
    )
    g = (-torch.rand(1, 193, 4, device="cuda")).requires_grad_()
    beta = torch.rand_like(g, requires_grad=True)
    inputs = q, k, v, g, beta
    dy = torch.randn_like(v)

    def run():
        y, _ = chunk.chunk_gated_delta_rule(
            *inputs, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )
        return (y, *torch.autograd.grad(y, inputs, dy))

    ref = run()
    with (
        patch.object(checkpointing, "is_activation_recomputing", return_value=True),
        patch.object(
            chunk, "recompute_w_u_fwd", side_effect=AssertionError("cache missed")
        ),
        reuse_gdn_state(),
    ):
        actual = run()
    for a, b in zip(ref, actual, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _packed_gradients(apply, q, k, packs):
    # Share Q and K across two calls with distinct boundaries, V, and gates.
    # Launch both before asking autograd to visit them in reverse order.
    outputs = [apply(q, k, v, g, beta, cu) for v, g, beta, cu in packs]
    results = []
    for o, (v, g, beta, cu) in reversed(list(zip(outputs, packs, strict=True))):
        do = torch.zeros_like(o)
        split = int(cu[1])
        do[:, split:] = 1
        grads = torch.autograd.grad(o, (q, k, v, g, beta), do)
        for grad in grads:
            assert grad[:, :split].count_nonzero().item() == 0
        results.append((o, *grads))
    return results


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_gva_replay_gradients_with_shared_normalized_keys():
    from megatron.core.activation_policy.recompute import checkpointing
    from qwen_sft.megatron.gdn_state import reuse_gdn_state

    chunk = import_module("fla.ops.gated_delta_rule.chunk")
    torch.manual_seed(228)

    def normalized():
        x = torch.randn(1, 193, 16, 128, device="cuda", dtype=torch.bfloat16)
        return torch.nn.functional.normalize(x, dim=-1).requires_grad_()

    q, k = normalized(), normalized()
    packs = [(
        torch.randn(1, 193, 32, 128, device="cuda", dtype=k.dtype).requires_grad_(),
        (-torch.rand(1, 193, 32, device="cuda")).requires_grad_(),
        torch.rand(1, 193, 32, device="cuda").requires_grad_(),
        torch.tensor([0, split, 193], device="cuda", dtype=torch.int32),
    ) for split in (67, 130)]

    def apply(q, k, v, g, beta, cu):
        with checkpointing.activation_recompute_context():
            return chunk.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=False)[0]

    reference = _packed_gradients(apply, q, k, packs)
    with patch.object(chunk, "recompute_w_u_fwd", side_effect=AssertionError("cache miss")), reuse_gdn_state():
        actual = _packed_gradients(apply, q, k, packs)
    for observed, expected in zip(actual, reference, strict=True):
        for a, b in zip(observed, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_fla_autograd_context_isolates_replayed_packs_on_cpu(monkeypatch):
    from collections import Counter
    from contextlib import nullcontext

    pytest.importorskip("fla")
    pytest.importorskip("megatron.core")
    from megatron.core.activation_policy.recompute import checkpointing
    from qwen_sft.megatron.gdn_state import reuse_gdn_state

    # Run FLA's actual native Function and saved-tensor boundary, substituting
    # a small differentiable BF16 operator for its CUDA-only kernel arithmetic.
    chunk = import_module("fla.ops.gated_delta_rule.chunk")
    calls = Counter()

    def lengths(cu):
        return cu.diff().repeat_interleave(cu.diff()).reshape(1, -1, 1, 1)

    def group(x):
        return x.repeat_interleave(2, dim=2)

    def reduce_groups(x):
        return x.unflatten(2, (-1, 2)).sum(3)

    def wy(k, v, beta, g, **kwargs):
        calls["wy"] += 1
        return group(k) * beta.unsqueeze(-1), v * g.unsqueeze(-1)

    def h(w, u, cu_seqlens, **kwargs):
        calls["h"] += 1
        return lengths(cu_seqlens) * u + w, u, None

    def intermediates(k, v, beta, g, cu_seqlens, chunk_indices, chunk_size, backward=False):
        wu = chunk.recompute_w_u_fwd if backward else wy
        w, u = wu(k=k, v=v, beta=beta, g=g, A=None, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        hist, new_v, _ = chunk.chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=chunk_size,
            initial_state=None, output_final_state=False, state_v_first=False,
        )
        return w + hist + new_v

    def forward(q, k, v, beta, g, cu_seqlens, chunk_indices, chunk_size, **kwargs):
        value = intermediates(k, v, beta, g, cu_seqlens, chunk_indices, chunk_size)
        return g, group(q) * value, None, None, None, None

    def backward(q, k, v, beta, g, do, cu_seqlens, chunk_indices, chunk_size, **kwargs):
        value = intermediates(k, v, beta, g, cu_seqlens, chunk_indices, chunk_size, backward=True)
        dout = group(q) * do
        dvalue = (1 + lengths(cu_seqlens)) * dout
        dq = reduce_groups(do * value)
        dk = reduce_groups(2 * dout * beta.unsqueeze(-1))
        return dq, dk, dvalue * g.unsqueeze(-1), (2 * dout * group(k)).sum(-1), (dvalue * v).sum(-1), None, None, None

    monkeypatch.setattr(chunk, "chunk_gated_delta_rule_fwd_h", h)
    monkeypatch.setattr(chunk, "recompute_w_u_fwd", wy)
    monkeypatch.setattr(chunk, "chunk_gated_delta_rule_fwd", forward)
    monkeypatch.setattr(chunk, "chunk_gated_delta_rule_bwd", backward)
    torch.manual_seed(228)

    def tensor(h, dims=()):
        return torch.randn(1, 6, h, *dims).to(torch.bfloat16).requires_grad_()

    q, k = tensor(2, (4,)), tensor(2, (4,))
    packs = [(tensor(4, (4,)), tensor(4), tensor(4), torch.tensor([0, cut, 6])) for cut in (2, 4)]

    def run(policy, replay=True):
        def apply(q, k, v, g, beta, cu):
            indices = torch.tensor([[0, 0], [1, 0]])
            with checkpointing.activation_recompute_context() if replay else nullcontext():
                y, _ = chunk.ChunkGatedDeltaRuleFunction.apply(
                    q, k, v, g, beta, 1., None, False, False, cu, None, indices,
                    False, False, None, None, False, False, None, 64,
                )
            return y

        calls.clear()
        with policy:
            result = _packed_gradients(apply, q, k, packs)
        return result, calls.copy()

    reference, uncached = run(nullcontext())
    actual, cached = run(reuse_gdn_state())
    assert uncached == {"wy": 4, "h": 4}
    assert cached == {"wy": 2, "h": 2}
    assert run(reuse_gdn_state(), replay=False)[1] == uncached
    for observed, expected in zip(actual, reference, strict=True):
        for a, b in zip(observed, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
