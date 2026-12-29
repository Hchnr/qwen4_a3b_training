"""Build Megatron THD metadata from the Action58 document boundaries."""

from dataclasses import dataclass
from itertools import accumulate
import os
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
    cpu_version: int
    owner_ref: weakref.ReferenceType


def flash_host_offsets_enabled() -> bool:
    """Explicit opt-in for the Flash-Next packed-offset validation fast path."""
    value = os.environ.get("QWEN_FLASH_HOST_OFFSETS", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_FLASH_HOST_OFFSETS must be 0 or 1")
    return value == "1"


def action58_cpu_offsets(offsets) -> Action58Offsets | None:
    """Recover the CPU copy only for the original, unmodified offset tensor."""
    if offsets is None or torch.compiler.is_compiling():
        return None
    metadata = getattr(offsets, "_action58_offsets", None)
    if (not isinstance(metadata, Action58Offsets) or offsets.is_inference()
            or not isinstance(metadata.owner_ref, weakref.ReferenceType)
            or metadata.owner_ref() is not offsets or not isinstance(metadata.cpu, torch.Tensor)
            or metadata.cpu.is_inference() or metadata.cpu.device.type != "cpu"
            or metadata.cpu.dtype != offsets.dtype or metadata.cpu.shape != offsets.shape
            or offsets._version != metadata.version or metadata.cpu._version != metadata.cpu_version):
        return None
    return metadata


def action58_packed_seq_params(input_ids, segment_lengths, *, retain_host_offsets: bool = False):
    total_tokens = input_ids.shape[1]
    offsets = (0, *accumulate(segment_lengths))
    if not segment_lengths or min(segment_lengths) <= 0 or offsets[-1] != total_tokens:
        raise ValueError("Action58 THD segments must cover every position exactly once")
    if retain_host_offsets:
        cpu_offsets = torch.tensor(offsets, dtype=torch.int32, device="cpu")
        cumulative = cpu_offsets.to(input_ids.device, copy=True)
        if not cumulative.is_inference():
            cumulative._action58_offsets = Action58Offsets(
                cpu_offsets, total_tokens, cumulative._version, cpu_offsets._version, weakref.ref(cumulative))
    else:
        cumulative = torch.tensor(offsets, dtype=torch.int32, device=input_ids.device)
    maximum = max(segment_lengths)
    return Action58PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cumulative, cu_seqlens_kv=cumulative,
        max_seqlen_q=maximum, max_seqlen_kv=maximum, total_tokens=total_tokens,
    )
