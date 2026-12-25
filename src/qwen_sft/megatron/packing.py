"""Build Megatron THD metadata from the Action58 document boundaries."""

from dataclasses import dataclass
from itertools import accumulate

import torch
from megatron.core.packed_seq_params import PackedSeqParams


class Action58PackedSeqParams(PackedSeqParams):
    """THD offsets with a maximum segment length derived from the batch."""


@dataclass(frozen=True)
class Action58Offsets:
    cpu: torch.Tensor
    total_tokens: int
    version: int


def action58_cpu_offsets(offsets) -> Action58Offsets | None:
    """Recover the CPU copy only for the original, unmodified offset tensor."""
    if offsets is None or torch.compiler.is_compiling():
        return None
    metadata = getattr(offsets, "_action58_offsets", None)
    if metadata is None or offsets._version != metadata.version:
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
            cumulative._action58_offsets = Action58Offsets(cpu_offsets, total_tokens, cumulative._version)
    else:
        cumulative = torch.tensor(offsets, dtype=torch.int32, device=input_ids.device)
    maximum = max(segment_lengths)
    return Action58PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cumulative, cu_seqlens_kv=cumulative,
        max_seqlen_q=maximum, max_seqlen_kv=maximum, total_tokens=total_tokens,
    )
