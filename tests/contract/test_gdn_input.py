"""Validate the native fused GDN stream policy on packed CUDA inputs."""
from contextlib import nullcontext

import pytest
import torch

from qwen_sft.megatron.gdn_input import single_stream_gdn_input


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length", [133, 16384])
@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16])
def test_single_stream_gdn_matches_native(length, gate_dtype):
    pytest.importorskip("causal_conv1d")
    from megatron.core.fusions import fused_pre_gated_delta_rule as fusion

    if fusion.causal_conv1d_bwd_function is None:
        pytest.skip("requires causal-conv1d built for this Torch/CUDA")
    torch.manual_seed(153)
    x = torch.randn(length, 1, 12352, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16) * .1).requires_grad_()
    a = (torch.randn(32, device="cuda", dtype=gate_dtype) * .2).requires_grad_()
    d = (torch.randn(32, device="cuda", dtype=gate_dtype) * .2).requires_grad_()
    offsets = [0, 67, 133] if length == 133 else [0, 133, *range(2048, length + 1, 2048)]
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    seq = torch.repeat_interleave(
        torch.arange(len(offsets) - 1, device="cuda", dtype=torch.int32),
        cu.diff(), output_size=length,
    )[None]

    def forward():
        return fusion.fused_streamed_pre_gated_delta_rule(
            x, w, None, a, d, num_key_heads=16, num_value_heads=32,
            key_head_dim=128, value_head_dim=128, cu_seqlens=cu, seq_idx=seq,
        )

    with torch.no_grad():
        upstream = tuple(torch.randn_like(y) * .01 for y in forward())
    reference = None
    native_stream = fusion._get_side_stream
    for context in (nullcontext(), single_stream_gdn_input()):
        with context:
            outputs = forward()
            gradients = torch.autograd.grad(outputs, (x, w, a, d), upstream)
            torch.cuda.synchronize()
            values = tuple(t.detach().float().cpu() for t in (*outputs, *gradients))
        assert fusion._get_side_stream is native_stream
        if reference is None:
            reference = values
        else:
            for actual, expected in zip(values[:6], reference[:6], strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            # Parallel native reductions may accumulate FP32 gradients in a
            # different order. Bound their relative L2 error explicitly.
            for actual, expected in zip(values[6:], reference[6:], strict=True):
                error = (actual - expected).norm() / expected.norm().clamp_min(1e-20)
                assert error.item() < 1e-4
