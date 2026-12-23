"""Reuse native dense QSA for Action58 packs of short documents."""

from itertools import accumulate
from types import MethodType

import torch
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QwenSparseSelfAttention
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.utils import get_pg_size


class _Action58PackedSeqParams(PackedSeqParams):
    """THD offsets with a maximum segment length derived from the Action58 batch."""


def action58_packed_seq_params(input_ids, segment_lengths):
    total_tokens = input_ids.shape[1]
    offsets = (0, *accumulate(segment_lengths))
    if not segment_lengths or min(segment_lengths) <= 0 or offsets[-1] != total_tokens:
        raise ValueError("Action58 THD segments must cover every position exactly once")
    cumulative = torch.tensor(offsets, dtype=torch.int32, device=input_ids.device)
    maximum = max(segment_lengths)
    return _Action58PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cumulative, cu_seqlens_kv=cumulative,
        max_seqlen_q=maximum, max_seqlen_kv=maximum, total_tokens=total_tokens,
    )


def _can_skip_action58_indexer(self, hidden_states, packed_seq_params=None):
    packed = packed_seq_params
    if (
        isinstance(packed, _Action58PackedSeqParams)
        and packed.qkv_format == "thd"
        and not self.config.qsa_force_sparse
        and self.config.context_parallel_size == 1
        and packed.local_cp_size is None
        and packed.cu_seqlens_q_padded is None
        and packed.cu_seqlens_kv_padded is None
        and packed.cu_seqlens_q is packed.cu_seqlens_kv
        and type(packed.max_seqlen_q) is int
        and packed.max_seqlen_q == packed.max_seqlen_kv
    ):
        sequence_length = hidden_states.shape[0]
        if self.config.sequence_parallel:
            sequence_length *= get_pg_size(self.pg_collection.tp)
        # The native indexer selects every visible complete block on this
        # route. The partial current block is always visible as well.
        ratio = self.indexer.compress_ratio
        limit = self.indexer.block_topk * ratio + ratio - 1
        if sequence_length == packed.total_tokens and 0 < packed.max_seqlen_q <= limit:
            return True
    return QwenSparseSelfAttention._can_skip_indexer(self, hidden_states, packed)


def enable_action58_packed_qsa(models):
    for model in models:
        for module in model.modules():
            if type(module) is QwenSparseSelfAttention:
                module._can_skip_indexer = MethodType(_can_skip_action58_indexer, module)
    return models
