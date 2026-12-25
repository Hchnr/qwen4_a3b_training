from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
from qwen_sft.megatron.conv_replay import _reuse


class Kernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda **kw: self.calls.append(kw)


def fixture():
    native, cached = Kernel(), Kernel()
    ops = SimpleNamespace(causal_conv1d_fwd_kernel=native, causal_conv1d_fwd=lambda **kw: ("native", None))
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    kw = dict(x=x, y=object(), weight=object(), cu_seqlens=object(),
              ACTIVATION="silu", initial_state=None, residual=None, bias=None)
    return ops, native, cached, kw


def backward_args(kw):
    return {**{k: kw[k] for k in ("x", "weight", "cu_seqlens", "initial_state", "residual")},
            "activation": None, "output_final_state": False}


def test_replay_cache_is_consumed_and_patches_restored():
    ops, native, cached, kw = fixture()
    original = ops.causal_conv1d_fwd
    value = object()
    with patch.object(torch, "empty_like", return_value=value), _reuse(ops, lambda: True, cached):
        ops.causal_conv1d_fwd_kernel[(1,)](**kw)
        assert cached.calls[0]["preact"] is value and not native.calls
        assert ops.causal_conv1d_fwd(**backward_args(kw)) == (value, None)
        assert not hasattr(kw["x"], "_qwen_conv_preact")
    assert ops.causal_conv1d_fwd is original and ops.causal_conv1d_fwd_kernel is native


@pytest.mark.parametrize("change", [{"ACTIVATION": None}, {"bias": object()}, {"initial_state": object()}])
def test_unsupported_convolution_uses_native(change):
    ops, native, cached, kw = fixture()
    kw.update(change)
    with _reuse(ops, lambda: True, cached):
        ops.causal_conv1d_fwd_kernel[(1,)](**kw)
    assert len(native.calls) == 1 and not cached.calls


def test_original_forward_does_not_keep_cache():
    ops, native, cached, kw = fixture()
    with _reuse(ops, lambda: False, cached):
        ops.causal_conv1d_fwd_kernel[(1,)](**kw)
    assert len(native.calls) == 1 and not cached.calls


@pytest.mark.parametrize("mismatch", [False, True])
def test_missing_or_mismatched_backward_rejected_and_cleaned(mismatch):
    ops, native, cached, kw = fixture()
    with patch.object(torch, "empty_like", return_value=object()):
        with pytest.raises(RuntimeError, match="Convolution backward|Incomplete convolution"):
            with _reuse(ops, lambda: True, cached):
                ops.causal_conv1d_fwd_kernel[(1,)](**kw)
                if mismatch:
                    ops.causal_conv1d_fwd(**{**backward_args(kw), "weight": object()})
    assert not hasattr(kw["x"], "_qwen_conv_preact")
    assert ops.causal_conv1d_fwd_kernel is native


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n,offsets", [(133, [0, 67, 133]), (12288, [0, 133, 2048, 4096, 6144, 8192, 10240, 12288])])
def test_cuda_outputs_and_gradients_match(n, offsets):
    from importlib import import_module
    from qwen_sft.megatron.conv_kernel import cached_conv_fwd_kernel
    ops = import_module("fla.modules.causal_conv1d.ops")
    torch.manual_seed(24)
    base = torch.randn(1, n, 12352, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(8192, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cpu = torch.tensor(offsets, dtype=torch.int32)
    kw = dict(weight=weight, activation="silu", cu_seqlens=cpu.cuda(), cu_seqlens_cpu=cpu)
    expected = ops.causal_conv1d(base[..., :8192], **kw)[0]
    dy = torch.randn_like(expected)
    expected_grad = torch.autograd.grad(expected, (base, weight), dy)
    with _reuse(ops, lambda: True, cached_conv_fwd_kernel):
        actual = ops.causal_conv1d(base[..., :8192], **kw)[0]
        actual_grad = torch.autograd.grad(actual, (base, weight), dy)
    for a, b in zip((actual, *actual_grad), (expected, *expected_grad), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
