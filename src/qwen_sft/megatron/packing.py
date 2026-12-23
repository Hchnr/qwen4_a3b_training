"""Build Megatron THD metadata from the Action58 document boundaries."""

from itertools import accumulate

import torch
from megatron.core.packed_seq_params import PackedSeqParams


class Action58PackedSeqParams(PackedSeqParams):
    """THD offsets with a maximum segment length derived from the batch."""


def action58_packed_seq_params(input_ids, segment_lengths):
    total_tokens = input_ids.shape[1]
    offsets = (0, *accumulate(segment_lengths))
    if not segment_lengths or min(segment_lengths) <= 0 or offsets[-1] != total_tokens:
        raise ValueError("Action58 THD segments must cover every position exactly once")
    cumulative = torch.tensor(offsets, dtype=torch.int32, device=input_ids.device)
    maximum = max(segment_lengths)
    return Action58PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cumulative, cu_seqlens_kv=cumulative,
        max_seqlen_q=maximum, max_seqlen_kv=maximum, total_tokens=total_tokens,
    )
