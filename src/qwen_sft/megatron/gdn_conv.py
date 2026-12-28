"""Use the SM90 causal convolution for packed BF16 dense Qwen3.5/Qwen3.8 GDN inputs."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch

from .packing import action58_cpu_offsets


def _sequence_ids(offsets, metadata):
    # The same versioned offsets are passed through forward and checkpoint replay.
    cached = getattr(offsets, "_qwen35_cuda_conv_sequence_ids", None)
    if cached is not None and cached[0] == metadata.version:
        return cached[1]
    lengths = metadata.cpu.diff()
    segments = torch.arange(lengths.numel(), dtype=torch.int32, device="cpu")
    ids = segments.repeat_interleave(lengths, output_size=metadata.total_tokens).unsqueeze(0).to(offsets.device)
    offsets._qwen35_cuda_conv_sequence_ids = metadata.version, ids
    return ids


@torch.compiler.disable
def _packed_conv(native, kernel, x, weight, bias=None, activation=None, initial_state=None,
                 output_final_state=False, cu_seqlens=None, **kwargs):
    metadata = action58_cpu_offsets(cu_seqlens)
    if (metadata is None or kwargs or not x.is_cuda or x.dtype != torch.bfloat16
            or x.ndim != 3 or x.shape[:2] != (1, metadata.total_tokens)
            or weight.ndim != 2 or weight.shape[1] != 4 or x.shape[2] != weight.shape[0]
            or x.shape[2] not in (8192, 10240)
            or x.stride(-1) != 1 or x.stride(1) % 8 or x.stride(0) % 8
            or initial_state is not None or output_final_state
            or activation not in ("silu", "swish")):
        return native(x=x, weight=weight, bias=bias, activation=activation, initial_state=initial_state,
                      output_final_state=output_final_state, cu_seqlens=cu_seqlens, **kwargs)
    result = kernel(x.transpose(1, 2), weight, bias, seq_idx=_sequence_ids(cu_seqlens, metadata),
                    activation=activation)
    return result.transpose(1, 2), None


@contextmanager
def packed_gdn_cuda_convolution():
    from causal_conv1d import causal_conv1d_fn
    from megatron.core.ssm.gated_delta_net import gdn

    with patch.object(gdn, "causal_conv1d", partial(_packed_conv, gdn.causal_conv1d, causal_conv1d_fn)):
        yield
