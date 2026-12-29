"""Build Megatron THD metadata from the Action58 document boundaries."""

from dataclasses import dataclass
from itertools import accumulate
import weakref

import torch
from megatron.core.packed_seq_params import PackedSeqParams


class Action58PackedSeqParams(PackedSeqParams):
    """THD offsets with a maximum segment length derived from the batch."""


@dataclass(frozen=True)
class Action58Offsets:
    cpu: torch.Tensor
    total_tokens: int
    version: int


@dataclass(frozen=True)
class Action58ValidationOffsets:
    """Offsets and identity recorded by our own just-created tensor constructor.

    Tensor versions catch ordinary PyTorch in-place writes, but cannot catch
    modifications via .data or external raw CUDA pointers. The latter must be
    excluded by the caller's data-flow contract; this is opt-in diagnostics.
    """
    offsets: tuple[int, ...]
    total_tokens: int
    version: int
    data_ptr: int
    device: torch.device
    tensor_ref: weakref.ReferenceType


def action58_validation_offsets(offsets):
    """Use only recognized constructor metadata; reject known stale metadata."""
    if offsets is None or torch.compiler.is_compiling():
        return None
    metadata = getattr(offsets, '_action58_validation_offsets', None)
    if metadata is None:
        return None
    if (type(metadata) is not Action58ValidationOffsets
            or type(metadata.offsets) is not tuple
            or any(type(value) is not int for value in metadata.offsets)
            or type(metadata.total_tokens) is not int
            or not isinstance(metadata.tensor_ref, weakref.ReferenceType)
            or offsets.dtype != torch.int32 or offsets.ndim != 1
            or offsets.stride() != (1,) or offsets.storage_offset() != 0
            or offsets.numel() != len(metadata.offsets)
            or metadata.tensor_ref() is not offsets
            or offsets._version != metadata.version
            or offsets.data_ptr() != metadata.data_ptr
            or offsets.device != metadata.device):
        raise ValueError('Action58 trusted offset metadata is stale or malformed')
    return metadata


def action58_cpu_offsets(offsets) -> Action58Offsets | None:
    """Recover the CPU copy only for the original, unmodified offset tensor."""
    if offsets is None or torch.compiler.is_compiling():
        return None
    metadata = getattr(offsets, "_action58_offsets", None)
    if metadata is None or offsets._version != metadata.version:
        return None
    return metadata


def action58_packed_seq_params(input_ids, segment_lengths, *, retain_host_offsets: bool = False,
                               retain_validation_offsets: bool = False):
    if type(retain_validation_offsets) is not bool:
        raise ValueError('retain_validation_offsets must be boolean')
    total_tokens = input_ids.shape[1]
    offsets = (0, *accumulate(segment_lengths))
    if not segment_lengths or min(segment_lengths) <= 0 or offsets[-1] != total_tokens:
        raise ValueError("Action58 THD segments must cover every position exactly once")
    if retain_host_offsets:
        cpu_offsets = torch.tensor(offsets, dtype=torch.int32, device="cpu")
        cumulative = cpu_offsets.to(input_ids.device, copy=True)
        if not cumulative.is_inference():
            cumulative._action58_offsets = Action58Offsets(cpu_offsets, total_tokens, cumulative._version)
    else:
        cumulative = torch.tensor(offsets, dtype=torch.int32, device=input_ids.device)
    if retain_validation_offsets:
        if cumulative.is_inference():
            raise ValueError('Action58 validation offsets require versioned tensors')
        cumulative._action58_validation_offsets = Action58ValidationOffsets(
            offsets, total_tokens, cumulative._version, cumulative.data_ptr(), cumulative.device,
            weakref.ref(cumulative))
    maximum = max(segment_lengths)
    return Action58PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cumulative, cu_seqlens_kv=cumulative,
        max_seqlen_q=maximum, max_seqlen_kv=maximum, total_tokens=total_tokens,
    )
