"""Bound staging memory for cross-dtype CPU optimizer transfers."""

from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def cpu_offload_copy_bounds():
    import torch
    from megatron.core.optimizer import rounding
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    original_round = rounding.round
    original_copy = torch.Tensor.copy_
    original_set_grads = HybridDeviceOptimizer._set_sub_optimizer_grads
    chunk_elements = 1 << 24

    def is_large_contiguous_copy(dst, src):
        return (src.shape == dst.shape and src.numel() > chunk_elements
                and src.is_contiguous() and dst.is_contiguous())

    def copy_in_chunks(dst, src):
        # The caller's CUDA stream orders the temporary buffers and transfers.
        flat_src, flat_dst = src.view(-1), dst.view(-1)
        for start in range(0, flat_src.numel(), chunk_elements):
            chunk = slice(start, start + chunk_elements)
            original_copy(flat_dst[chunk], flat_src[chunk], non_blocking=True)
        return dst

    def round_with_bounded_staging(dst, src, rounding="nearest", seed=0):
        # A non-blocking FP32 CPU to BF16 CUDA copy can allocate a GPU
        # staging tensor as large as the source. Bound it to 64 MiB per copy.
        if (rounding == "nearest" and src.device.type == "cpu" and src.dtype == torch.float32
                and dst.is_cuda and dst.dtype == torch.bfloat16 and is_large_contiguous_copy(dst, src)):
            copy_in_chunks(dst, src)
            return
        original_round(dst, src, rounding, seed)

    def copy_grad_with_bounded_staging(dst, src, non_blocking=False):
        if (non_blocking and src.is_cuda and src.dtype == torch.bfloat16
                and dst.device.type == "cpu" and dst.dtype == torch.float32
                and is_large_contiguous_copy(dst, src)):
            return copy_in_chunks(dst, src)
        return original_copy(dst, src, non_blocking=non_blocking)

    def set_grads_with_bounded_staging(optimizer):
        # Resuming populates optimizer moments with synthetic BF16 grads.
        # Keep the native buffer allocation and D2H completion event.
        with patch.object(torch.Tensor, "copy_", copy_grad_with_bounded_staging):
            original_set_grads(optimizer)

    with (
        patch.object(rounding, "round", round_with_bounded_staging),
        patch.object(HybridDeviceOptimizer, "_set_sub_optimizer_grads", set_grads_with_bounded_staging),
    ):
        yield
