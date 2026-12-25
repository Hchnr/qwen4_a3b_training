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
