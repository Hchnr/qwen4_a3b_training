"""Opt-in local reduction for deduplicated trainable Engram lookups.

Repeated index-select backward uses a fixed row order and FP32 segment sums,
then rounds once to the input dtype. It does not change PyTorch global settings.
Cross-device or cross-version bitwise identity is not guaranteed. This module is
not connected to the guarded training recipe until explicitly enabled.
"""
import torch
from torch.autograd.function import once_differentiable

class _StableSelect(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, inverse):
        if values.ndim != 2 or inverse.ndim != 1 or inverse.dtype != torch.int64:
            raise ValueError('expected 2-D values and 1-D int64 inverse')
        if values.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError('Engram selection requires a real floating-point input')
        if values.device != inverse.device:
            raise ValueError('Engram values and inverse must be on the same device')
        ctx.save_for_backward(inverse)
        ctx.num_rows = values.shape[0]
        ctx.input_dtype = values.dtype
        return values.index_select(0, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        inverse, = ctx.saved_tensors
        if inverse.numel() == 0:
            return grad_output.new_zeros((ctx.num_rows, grad_output.shape[1])), None
        order = torch.argsort(inverse, stable=True)
        counts = torch.bincount(inverse, minlength=ctx.num_rows)
        accumulate_dtype = torch.float64 if grad_output.dtype == torch.float64 else torch.float32
        sorted_grad = grad_output.index_select(0, order).to(accumulate_dtype)
        return torch.segment_reduce(sorted_grad, 'sum', lengths=counts, axis=0).to(ctx.input_dtype), None

def stable_engram_select(values, inverse):
    """Expand unique rows; reduce repeated-row gradients in stable FP32 order.

    The Engram path supplies 2-D floating-point values and 1-D int64 inverse
    indices on the same device. Only first-order gradients are supported;
    native index_select retains its forward values and bounds validation.
    """
    return _StableSelect.apply(values, inverse)


def set_stable_engram_reduction(embedding, enabled):
    """Opt this embedding into stable deduplicated backward, or disable it.

    This is an experimental per-instance switch. Call it after the embedding's
    deduplication setting is established; no global training defaults change.
    """
    if type(enabled) is not bool:
        raise ValueError('enabled must be a bool')
    if enabled and not getattr(embedding, '_qwen_sft_deduplicate_requests', False):
        raise ValueError('stable Engram reduction requires deduplicated requests')
    embedding._qwen_sft_stable_dedup_backward = enabled
