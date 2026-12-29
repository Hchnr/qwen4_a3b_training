"""Precision, noncontiguous and autocast contracts for opt-in Engram reduction."""
import pytest
import torch

from qwen_sft.megatron.stable_engram_select import stable_engram_select


def _reference(grad, inverse, rows, dtype):
    accumulation = torch.float64 if dtype == torch.float64 else torch.float32
    result = torch.zeros((rows, grad.shape[1]), dtype=accumulation)
    # Sequential CPU addition supplies an independent reference for each row.
    for i, row in enumerate(inverse.cpu().tolist()):
        result[row] += grad[i].detach().cpu().to(accumulation)
    return result.to(dtype)


@pytest.mark.parametrize('dtype', [torch.float16, torch.float64])
def test_additional_declared_cpu_precision(dtype):
    values = torch.arange(24, dtype=torch.float32).reshape(4, 6).t().to(dtype).detach().requires_grad_()
    inverse = torch.tensor([3, 0, 3, 1, 3, 1], dtype=torch.int64)
    upstream = (torch.arange(24, dtype=torch.float32).reshape(4, 6).t() / 8).to(dtype)
    actual = stable_engram_select(values, inverse)
    assert torch.equal(actual, values.index_select(0, inverse))
    actual.backward(upstream)
    assert torch.equal(values.grad, _reference(upstream, inverse, values.shape[0], dtype))


def test_double_first_order_gradcheck():
    values = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    inverse = torch.tensor([4, 1, 1, 3, 1], dtype=torch.int64)
    assert torch.autograd.gradcheck(lambda x: stable_engram_select(x, inverse), (values,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_cuda_noncontiguous_values_and_upstream(dtype):
    values = torch.arange(24, device='cuda', dtype=torch.float32).reshape(4, 6).t().to(dtype).detach().requires_grad_()
    inverse = torch.tensor([3, 0, 3, 1, 3, 1], device='cuda', dtype=torch.int64)
    upstream = (torch.arange(24, device='cuda', dtype=torch.float32).reshape(4, 6).t() / 8).to(dtype)
    assert not values.is_contiguous()
    assert not upstream.is_contiguous()
    result = stable_engram_select(values, inverse)
    assert result.dtype == dtype
    assert torch.equal(result, values.index_select(0, inverse))
    result.backward(upstream)
    assert values.grad.dtype == dtype
    assert torch.equal(values.grad.cpu(), _reference(upstream, inverse, values.shape[0], dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('backward_under_autocast', [False, True])
def test_cuda_autocast_preserves_selection_dtype_and_reduction(dtype, backward_under_autocast):
    values = torch.arange(15, device='cuda', dtype=torch.float32).reshape(5, 3).to(dtype).detach().requires_grad_()
    inverse = torch.tensor([1, 4, 1, 1], device='cuda', dtype=torch.int64)
    upstream = torch.tensor([[0.5, 0.25, -1], [1, -0.25, 0], [-0.5, 0.5, 0.25],
                             [0.25, -0.125, 0.5]], device='cuda', dtype=dtype)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = stable_engram_select(values, inverse)
        assert output.dtype == dtype
        assert torch.equal(output, values.index_select(0, inverse))
        if backward_under_autocast:
            output.backward(upstream)
    if not backward_under_autocast:
        output.backward(upstream)
    assert values.grad.dtype == dtype
    assert torch.equal(values.grad.cpu(), _reference(upstream, inverse, values.shape[0], dtype))
