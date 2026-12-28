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


def _cumulative(lengths, device, retain_host_offsets):
    offsets = (0, *accumulate(lengths))
    if not retain_host_offsets:
        return torch.tensor(offsets, dtype=torch.int32, device=device)
    cpu_offsets = torch.tensor(offsets, dtype=torch.int32, device="cpu")
    cumulative = cpu_offsets.to(device, copy=True)
    if not cumulative.is_inference():
        cumulative._action58_offsets = Action58Offsets(cpu_offsets, offsets[-1], cumulative._version)
    return cumulative


def action58_packed_seq_params(input_ids, segment_lengths, *, logical_segment_lengths=(), retain_host_offsets=False):
    """Describe the physical THD rows and each segment's valid causal prefix."""
    total_tokens = input_ids.shape[1]
    if not segment_lengths or min(segment_lengths) <= 0 or sum(segment_lengths) != total_tokens:
        raise ValueError("Action58 THD segments must cover every position exactly once")
    if logical_segment_lengths and (
        len(logical_segment_lengths) != len(segment_lengths)
        or any(not 0 < n <= width for n, width in zip(logical_segment_lengths, segment_lengths, strict=True))
    ):
        raise ValueError("Action58 logical lengths must fit the corresponding physical segments")
    physical = _cumulative(segment_lengths, input_ids.device, retain_host_offsets)
    logical = physical
    metadata = {}
    if logical_segment_lengths:
        has_gaps = tuple(segment_lengths) != tuple(logical_segment_lengths)
        if has_gaps:
            logical = _cumulative(logical_segment_lengths, input_ids.device, retain_host_offsets)
        metadata = dict(cu_seqlens_q_padded=physical, cu_seqlens_kv_padded=physical, pad_between_seqs=has_gaps)
    maximum = max(segment_lengths)
    return Action58PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=logical, cu_seqlens_kv=logical,
        max_seqlen_q=maximum, max_seqlen_kv=maximum, total_tokens=total_tokens, **metadata,
    )
