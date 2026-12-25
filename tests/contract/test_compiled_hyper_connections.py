from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.hyper_connections import compiled_hyper_connections


def test_hyper_connection_read_compiles_fixed_cuda_shapes_only(monkeypatch):
    gated_residual = pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual")
    from megatron.bridge.models.qwen.qwen4_exp.modeling import gated_residual_math

    configured = []
    invoked = []

    def fake_compile(reference, **kwargs):
        configured.append((reference, kwargs))

        def apply(*args):
            invoked.append((reference, args))
            return reference.__name__

        return apply

    monkeypatch.setattr(torch, "compile", fake_compile)
    cpu = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    cuda = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    activate = gated_residual.activate_residual_gate
    mix = gated_residual.mix_residual_streams

    with compiled_hyper_connections():
        torch.testing.assert_close(gated_residual.activate_residual_gate(cpu, 4), activate(cpu, 4))
        torch.testing.assert_close(gated_residual.mix_residual_streams(cpu, cpu, 4), mix(cpu, cpu, 4))
        assert invoked == []
        assert gated_residual.activate_residual_gate(cuda, 4) == "_activate_reference"
        assert gated_residual.mix_residual_streams(cuda, cuda, 4) == "_mix_reference"

    assert gated_residual.activate_residual_gate is activate
    assert gated_residual.mix_residual_streams is mix
    references = [gated_residual_math._activate_reference, gated_residual_math._mix_reference]
    assert [reference for reference, _ in configured] == references
    assert [reference for reference, _ in invoked] == references
    for _, config in configured:
        assert config == dict(
            backend="inductor", fullgraph=True, dynamic=False,
            options={"emulate_precision_casts": True, "triton.cudagraphs": False},
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA GPU")
def test_hc_write_bf16():
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires SM90 or later")
    from qwen_sft.megatron.hc_write import _Write

    generator = torch.Generator(device="cuda").manual_seed(142)
    args = [torch.randn(1024, 1, c, device="cuda", dtype=torch.bfloat16, requires_grad=True,
                        generator=generator) for c in (8192, 4, 2048)]
    r, g, x = args
    ref = r + (g.unsqueeze(-1) * x.unsqueeze(2)).flatten(2)
    y = _Write.apply(*args)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    d = torch.randn_like(y)
    actual = torch.autograd.grad(y, args, d)
    expected = torch.autograd.grad(ref, args, d)
    for a, b in zip(actual, expected, strict=True):
        assert (a - b).float().norm() <= b.float().norm() * 1e-4


def test_joint_projection_preserves_both_weight_gradients():
    from qwen_sft.megatron.hyper_connections import _joint_projection

    x, w, g = [torch.randn(*s, requires_grad=True, dtype=torch.float64)
               for s in ((8, 1, 64), (256, 64), (4, 64))]
    actual = _joint_projection(x, w, g)
    expected = (x @ w.T, x @ g.T)
    torch.testing.assert_close(actual, expected)
    grads = tuple(torch.randn_like(t) for t in expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, w, g), grads),
                               torch.autograd.grad(expected, (x, w, g), grads))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_hc_grad_fuses_both_bf16_additions():
    norms = pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp.modeling.norms")
    from qwen_sft.megatron.hc_grad import SplitNorm

    torch.manual_seed(91)
    x = torch.randn(133, 1, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(8192, device=x.device, dtype=x.dtype, requires_grad=True)
    grads = [torch.randn_like(x) for _ in range(3)]
    z = norms.grouped_rmsnorm(x, w, 4, 1e-6)
    outputs = SplitNorm.apply(x, w, 1e-6)
    expected = torch.autograd.grad((z, z, x), (x, w), grads)
    actual = torch.autograd.grad(outputs, (x, w), grads)
    for a, b in zip((*outputs, *actual), (z, z, x, *expected), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
