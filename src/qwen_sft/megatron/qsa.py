"""Reuse native dense QSA for Action58 packs of short documents."""

from types import MethodType

from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QwenSparseSelfAttention
from megatron.core.utils import get_pg_size

from .packing import Action58PackedSeqParams


def _can_skip_action58_indexer(self, hidden_states, packed_seq_params=None):
    packed = packed_seq_params
    if (
        isinstance(packed, Action58PackedSeqParams)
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


def enable_action58_packed_qsa(models, *, static=False):
    for model in models:
        for module in model.modules():
            if type(module) is QwenSparseSelfAttention:
                module._can_skip_indexer = MethodType(_can_skip_action58_indexer, module)
                if static:
                    from .static_qsa import fast_flex

                    attention = module.core_attention
                    if attention.sparse_backend != "flex":
                        raise ValueError("static_packed_qsa requires the FlexAttention backend")
                    attention._flex_forward = MethodType(fast_flex, attention)
    return models
