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
