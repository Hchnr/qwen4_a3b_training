"""Verify the packed GDN gradient destination without changing the split or convolution math."""

import pytest
import torch

from qwen_sft.megatron.gdn_projection_grad import _ProjectedCausalConv


def _compare_split_conv(seq_idx, reference_conv, forward_kernel, backward_kernel, *, gate_grads=True):
    _, tokens = seq_idx.shape
    device = seq_idx.device
    generator = torch.Generator(device=device).manual_seed(832)

    def randn(*shape):
        return torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)

    projected = randn(1, tokens, 12_352)
    weight = randn(8192, 4)
    grads = (randn(1, tokens, 8192), randn(1, tokens, 4096), randn(1, tokens, 32), randn(1, tokens, 32))
    dx_views = []

    def tracked_backward(x, w, bias, dy, segments, initial, dfinal, dx, return_dinitial, activation):
        assert dx.shape == x.shape == (1, 8192, tokens)
        assert dx.stride(1) == 1 and dx.stride(2) == 12_352
        assert dx.untyped_storage().nbytes() == projected.numel() * projected.element_size()
        assert segments is seq_idx
        dx_views.append(dx)
        return backward_kernel(x, w, bias, dy, segments, initial, dfinal, dx, return_dinitial, activation)

    def run(split_conv):
        inputs = projected.detach().requires_grad_(), weight.detach().requires_grad_()
        result = split_conv(*inputs)
        for gate in result[1:]:
            assert torch._C._is_alias_of(gate, inputs[0])
        used = slice(None) if gate_grads else slice(1)
        dx, dw = torch.autograd.grad(result[used], inputs, grads[used])
        return result, dx, dw

    ref = run(reference_conv)
    actual = run(lambda p, w: _ProjectedCausalConv.apply(p, w, seq_idx, forward_kernel, tracked_backward))
    for got, expected in zip((*actual[0], actual[1], actual[2]), (*ref[0], ref[1], ref[2]), strict=True):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert len(dx_views) == 1 and torch._C._is_alias_of(dx_views[0], actual[1])


@pytest.mark.parametrize("gate_grads", (True, False))
def test_cpu_convolution_targets_the_final_projection_grad(gate_grads):
    # A mock kernel with the native signature writes to caller-owned storage.
    # Only one tap participates, which gives an exact BF16 comparison of the
    # placement and handling of both used and unused gate outputs.
    def forward(x, w, bias, segments, initial, final, activation):
        assert all(arg is None for arg in (bias, initial, final)) and activation
        scale = (segments + 1).to(x.dtype).view(1, 1, -1)
        return x * scale * w[None, :, :1]

    def backward(x, w, bias, dy, segments, initial, dfinal, dx, return_dinitial, activation):
        assert not return_dinitial and activation
        scale = (segments + 1).to(x.dtype).view(1, 1, -1)
        dx.copy_((dy * w[None, :, :1]) * scale)
        dw = torch.zeros_like(w)
        dw[:, 0] = (dy * (x * scale)).sum(dim=(0, 2))
        return dx, dw, None, None

    def reference(p, w):
        qkv, gate, beta, alpha = p.split((8192, 4096, 32, 32), dim=-1)
        scale = (torch.arange(p.size(1), dtype=torch.int32) // 5 + 1).to(p.dtype).view(1, -1, 1)
        return (qkv * scale * w[:, 0]), gate, beta, alpha

    seq_idx = torch.arange(13, dtype=torch.int32).div(5, rounding_mode="floor").view(1, 13)
    _compare_split_conv(seq_idx, reference, forward, backward, gate_grads=gate_grads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native causal-conv CUDA")
def test_cuda_convolution_targets_the_final_projection_grad():
    from causal_conv1d import causal_conv1d_fn
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function, causal_conv1d_fwd_function

    tokens = 16_128
    # Irregular packed documents include a prefix shorter than the conv width.
    lengths = (2, 383, 641, 819, 1024, 429) * 4
    lengths += (tokens - sum(lengths),)
    seq_idx = torch.arange(len(lengths), device="cuda", dtype=torch.int32).repeat_interleave(
        torch.tensor(lengths, device="cuda"), output_size=tokens,
    ).view(1, tokens)

    def reference(p, w):
        qkv, gate, beta, alpha = p.split((8192, 4096, 32, 32), dim=-1)
        conv = causal_conv1d_fn(qkv.transpose(1, 2), w, seq_idx=seq_idx, activation="silu")
        return conv.transpose(1, 2), gate, beta, alpha

    # The installed C++ extension's deterministic weight-gradient mode allows an
    # exact local comparison. The same forward and dX kernels remain in use.
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        _compare_split_conv(seq_idx, reference, causal_conv1d_fwd_function, causal_conv1d_bwd_function)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
