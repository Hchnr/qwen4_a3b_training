"""Bound staging memory when the offloaded optimizer refreshes GPU weights."""

from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def cpu_offload_copy_bounds():
    import torch
    from megatron.core.optimizer import rounding

    original_round = rounding.round
    chunk_elements = 1 << 24

    def round_with_bounded_staging(dst, src, rounding="nearest", seed=0):
        # A non-blocking FP32 CPU to BF16 CUDA copy can allocate a GPU
        # staging tensor as large as the source. Bound it to 64 MiB per copy.
        if (rounding == "nearest" and src.device.type == "cpu" and src.dtype == torch.float32
                and dst.is_cuda and dst.dtype == torch.bfloat16 and src.shape == dst.shape
                and src.is_contiguous() and dst.is_contiguous() and src.numel() > chunk_elements):
            flat_src, flat_dst = src.view(-1), dst.view(-1)
            for start in range(0, flat_src.numel(), chunk_elements):
                chunk = slice(start, start + chunk_elements)
                original_round(flat_dst[chunk], flat_src[chunk], rounding, seed)
            return
        original_round(dst, src, rounding, seed)

    with patch.object(rounding, "round", round_with_bounded_staging):
        yield
