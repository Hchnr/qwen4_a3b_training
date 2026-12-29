"""Contracts for the opt-in sender-side Engram row reduction."""
import pytest
import torch
from types import SimpleNamespace

from qwen_sft.megatron.stable_engram_select import (
    set_stable_engram_reduction,
    stable_engram_select,
)


def _reference(grad, inverse, rows, dtype):
    # Deliberately sequential and independent of sort/segment implementation.
    ref = torch.zeros((rows, grad.shape[1]), dtype=torch.float32)
    for position, row in enumerate(inverse.cpu().tolist()):
        ref[row] += grad[position].cpu().float()
    return ref.to(dtype)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('indices', [[3, 1, 3, 3, 5, 1], [0, 1, 2, 3], [2, 2, 2, 2], []])
def test_forward_and_first_order_gradient(dtype, indices):
    generator = torch.Generator().manual_seed(19)
    values = torch.randn((7, 6), generator=generator).to(dtype).t().detach().requires_grad_()
    inverse = torch.tensor(indices, dtype=torch.int64)
    grad = torch.randn((7, len(indices)), generator=generator).to(dtype).t()
    flags = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled())
    actual = stable_engram_select(values, inverse)
    assert torch.equal(actual, values.index_select(0, inverse))
    actual.backward(grad)
    assert torch.equal(values.grad, _reference(grad, inverse, 6, dtype))
    assert flags == (torch.are_deterministic_algorithms_enabled(),
                     torch.is_deterministic_algorithms_warn_only_enabled())


def test_empty_source_and_invalid_indices():
    empty = torch.empty((0, 5), dtype=torch.bfloat16, requires_grad=True)
    stable_engram_select(empty, torch.empty(0, dtype=torch.long)).sum().backward()
    assert empty.grad.shape == (0, 5)
    with pytest.raises((IndexError, RuntimeError)):
        stable_engram_select(torch.zeros((2, 3)), torch.tensor([2]))
    with pytest.raises(ValueError, match='2-D values'):
        stable_engram_select(torch.zeros(2), torch.tensor([0]))
    with pytest.raises(ValueError, match='real floating-point'):
        stable_engram_select(torch.zeros((2, 3), dtype=torch.complex64), torch.tensor([0]))


def test_switch_is_explicit_and_requires_deduplication():
    embedding = SimpleNamespace()
    with pytest.raises(ValueError, match='requires deduplicated'):
        set_stable_engram_reduction(embedding, True)
    with pytest.raises(ValueError, match='must be a bool'):
        set_stable_engram_reduction(embedding, 1)
    embedding._qwen_sft_deduplicate_requests = True
    set_stable_engram_reduction(embedding, True)
    assert embedding._qwen_sft_stable_dedup_backward is True
    set_stable_engram_reduction(embedding, False)
    assert embedding._qwen_sft_stable_dedup_backward is False


def test_segment_sums_do_not_lose_small_values_in_other_rows():
    values = torch.zeros((2, 1), dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.tensor([[1048576.0], [0.0009765625]], dtype=torch.bfloat16)
    stable_engram_select(values, torch.tensor([0, 1])).backward(upstream)
    assert torch.equal(values.grad, upstream)


def test_fp32_reduction_has_expected_within_row_rounding():
    values = torch.zeros((1, 1), dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.tensor([[65536.0], [0.00390625], [-65536.0]], dtype=torch.bfloat16)
    stable_engram_select(values, torch.tensor([0, 0, 0])).backward(upstream)
    # FP32 sequential summation rounds away the middle term, unlike FP64.
    assert values.grad.item() == 0.0
    assert upstream.double().sum().item() == 0.00390625


def test_float64_input_keeps_float64_reduction():
    values = torch.zeros((2, 1), dtype=torch.float64, requires_grad=True)
    upstream = torch.tensor([[1.0e8], [1.0], [-1.0e8]], dtype=torch.float64)
    stable_engram_select(values, torch.tensor([1, 1, 1])).backward(upstream)
    assert values.grad.dtype == torch.float64
    assert values.grad[1].item() == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a CUDA GPU')
def test_cuda_repeated_indices_are_stable_and_match_reference():
    generator = torch.Generator().manual_seed(313)
    inverse = torch.randint(0, 32, (256,), generator=generator)
    grad = torch.randn((256, 16), generator=generator).bfloat16()
    reference = _reference(grad, inverse, 32, torch.bfloat16)
    device_inverse, device_grad = inverse.cuda(), grad.cuda()
    first = None
    for _ in range(30):
        values = torch.zeros((32, 16), device='cuda', dtype=torch.bfloat16, requires_grad=True)
        stable_engram_select(values, device_inverse).backward(device_grad)
        result = values.grad.cpu()
        assert torch.equal(result, reference)
        if first is not None:
            assert torch.equal(result, first)
        first = result


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a CUDA GPU')
def test_cuda_deterministic_mode_and_autocast_preserve_input_dtype():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        values = torch.zeros((3, 2), dtype=torch.float32, device='cuda', requires_grad=True)
        inverse = torch.tensor([1, 2, 1], dtype=torch.int64, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = stable_engram_select(values, inverse)
        assert result.dtype == torch.float32
        result.backward(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device='cuda'))
        assert values.grad.dtype == torch.float32
        assert torch.equal(values.grad.cpu(), torch.tensor([[0., 0.], [6., 8.], [3., 4.]]))
        assert torch.are_deterministic_algorithms_enabled()
        with pytest.raises(ValueError, match='same device'):
            stable_engram_select(values, inverse.cpu())
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
