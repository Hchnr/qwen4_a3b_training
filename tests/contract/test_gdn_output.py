"""Compare packed sigmoid RMSNorm and all three gradients to Transformer Engine."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("center", [True, False])
def test_gdn_output(center):
    RMSNorm = pytest.importorskip("transformer_engine.pytorch").RMSNorm
    from qwen_sft.megatron.gdn_output import SigNorm

    torch.manual_seed(95)
    x = torch.randn(
        1, 31, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    g = (
        torch.randn(31, 12352, device="cuda", dtype=x.dtype)[:, 8192:12288]
        .view_as(x)
        .requires_grad_()
    )
    m = RMSNorm(
        128, eps=1e-6, zero_centered_gamma=center, params_dtype=x.dtype, device="cuda"
    )
    with torch.no_grad():
        m.weight.normal_(0 if center else 1, 0.1)
    y = (m(x.view(-1, 128)) * g.reshape(-1, 128).float().sigmoid()).bfloat16()
    z = SigNorm.apply(x, g, m.weight, m.eps, center)
    dy = torch.randn_like(y)
    ref = (y, *torch.autograd.grad(y, (x, g, m.weight), dy))
    actual = (z, *torch.autograd.grad(z, (x, g, m.weight), dy))
    for a, b in zip(ref, actual, strict=True):
        assert (a - b).float().norm() < 5e-4 * a.float().norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fused_layout", [False, True])
def test_prepare_keeps_gate_view_and_matches_native(fused_layout):
    from types import SimpleNamespace

    pytest.importorskip("megatron.core.ssm.gated_delta_net.common")
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import (
        Qwen4ExpGatedDeltaNet,
    )
    from qwen_sft.megatron.gdn_output import _strided_prepare

    model = SimpleNamespace(
        config=SimpleNamespace(deterministic_mode=False),
        gdn_backend="fla",
        use_qk_l2norm=True,
        num_key_heads=16,
        num_value_heads=32,
        key_head_dim=128,
        value_head_dim=128,
        qk_dim_local_tp=2048,
        v_dim_local_tp=4096,
        _compute_gates=lambda *args: (args[0], {"beta": args[1]}),
    )
    x = torch.randn(1, 31, 12352, device="cuda", dtype=torch.bfloat16)
    gate = x[..., 8192:12288].view(1, 31, 32, 128)
    args = (
        model,
        x[..., :8192].contiguous().requires_grad_(),
        gate,
        x[..., -32:],
        x[..., -64:-32],
        1,
        31,
    )
    native = Qwen4ExpGatedDeltaNet._prepare_input_for_gated_delta_rule
    expected = native(*args, cp_size_headwise=1)
    actual = _strided_prepare(native, fused_layout=fused_layout)(
        *args, cp_size_headwise=1
    )
    assert actual["gate"] is gate and not gate.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    ref = tuple(expected[k] for k in ("q", "k", "v"))
    out = tuple(actual[k] for k in ("q", "k", "v"))
    grads = tuple(torch.randn_like(t) for t in ref)
    (dx,) = torch.autograd.grad(out, args[1], grads)
    (expected_dx,) = torch.autograd.grad(ref, args[1], grads)
    torch.testing.assert_close(dx, expected_dx, rtol=0, atol=0)
