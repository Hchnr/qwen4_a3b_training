"""Check datatype and byte semantics without initializing CUDA or NCCL."""

import pytest
import torch

from tools.benchmark_edp2 import make_buffers, parse_args, payload_elements


def test_default_and_fp32_reduce_options():
    assert parse_args([]).reduce_scatter_dtype == 'bf16'
    assert parse_args(['--reduce-scatter-dtype', 'fp32']).reduce_scatter_dtype == 'fp32'
    with pytest.raises(SystemExit):
        parse_args(['--reduce-scatter-dtype', 'fp16'])


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_payload_bytes_and_pair_identity(dtype):
    size = torch.empty((), dtype=dtype).element_size()
    assert payload_elements(1, dtype) * size == 2**20
    send, gathered, reduced = make_buffers(1, dtype, rank=11, slot=3, device='cpu')
    assert send.shape == reduced.shape == (2**20 // size,)
    assert gathered.numel() == 2 * send.numel()
    assert send.dtype == gathered.dtype == reduced.dtype == dtype
    assert (send[0].item(), gathered[0].item(), gathered[-1].item()) == (11, 3, 11)


def test_invalid_payload_or_rank_rejected():
    with pytest.raises(ValueError):
        payload_elements(0, torch.float32)
    with pytest.raises(ValueError):
        payload_elements(1, torch.float16)
    with pytest.raises(ValueError):
        make_buffers(1, torch.float32, rank=3, slot=2, device='cpu')
