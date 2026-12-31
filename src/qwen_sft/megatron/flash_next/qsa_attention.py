"""Packed Flash-Next QSA attention with explicitly returned indexer loss.

This is a restricted project-side subclass of the pinned QSA attention. It is
not installed in a builder and the production training guard remains active.
"""

from dataclasses import dataclass

import torch
from megatron.bridge.models.qwen.qwen3.modeling.rope import apply_rotary_pos_emb_absolute
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import (
    QwenSparseSelfAttention, _DENSE_QSA_SELECTION,
)

from .qsa_native import qsa_core_with_aux
from .qsa_packed_shortcut import all_blocks_selected
from .phase_diagnostics import mark


@dataclass(frozen=True)
class QSAAttentionResult:
    output: torch.Tensor
    bias: torch.Tensor | None
    kl_sum: torch.Tensor
    valid_queries: int
    pruned_queries: int


def qsa_attention_forward(attention, hidden_states, attention_mask, rotary_pos_emb,
                          packed_seq_params, segment_lengths, *, valid_lengths=None,
                          mtp=False, query_chunk=64):
    """Training-only native attention computation, plus its per-layer KL.

    The caller invokes this as part of an nn.Module forward so FSDP hooks run.
    It deliberately handles the exact THD/TP1/CP1 configuration only.
    """
    config = attention.config
    if (not getattr(config, 'qwen4_mrope', False) or getattr(config, 'flash_decode', False)
            or getattr(config, 'sequence_parallel', False)
            or getattr(config, 'context_parallel_size', 1) != 1
            or getattr(config, 'tensor_model_parallel_size', 1) != 1
            or getattr(attention, 'checkpoint_core_attention', False)
            or getattr(config, 'no_rope_freq', None)):
        raise ValueError('Flash-Next QSA requires eager THD core, mRoPE and TP=CP=1')
    if (packed_seq_params is None or packed_seq_params.qkv_format != 'thd'
            or hidden_states.ndim != 3 or hidden_states.shape[1] != 1
            or rotary_pos_emb is None):
        raise ValueError('Flash-Next QSA requires a packed THD batch and mRoPE')
    number=getattr(attention,'layer_number',None)
    phase_layer=48 if mtp else number-1 if type(number) is int and 1<=number<=48 else None
    shape_dense = attention._can_skip_indexer(hidden_states, packed_seq_params)
    shortcut_enabled = getattr(attention, '_flash_qsa_packed_shortcut', False)
    packed_dense = (not shape_dense and shortcut_enabled and all_blocks_selected(
        packed_seq_params, segment_lengths, attention.indexer, config))
    if shortcut_enabled and not (shape_dense or packed_dense):
        raise RuntimeError('packed QSA shortcut proof failed after WORLD staging')
    if shape_dense or packed_dense:
        mark('qsa.indexer.skip',layer=phase_layer)
        selection=_DENSE_QSA_SELECTION
    else:
        mark('qsa.indexer.enter',layer=phase_layer)
        selection=attention.indexer(hidden_states, rotary_pos_emb, packed_seq_params)
        mark('qsa.indexer.exit',layer=phase_layer)
    if getattr(config, 'attention_output_gate', False):
        query, key, value, gate = attention.get_query_key_value_tensors(hidden_states, None, output_gate=True)
    else:
        query, key, value = attention.get_query_key_value_tensors(hidden_states, None)
        gate = None
    query, key, value = query.squeeze(1), key.squeeze(1), value.squeeze(1)
    q_freqs, k_freqs = (rotary_pos_emb if isinstance(rotary_pos_emb, tuple)
                        else (rotary_pos_emb, rotary_pos_emb))
    if q_freqs is None or k_freqs is None:
        raise ValueError('Flash-Next QSA requires query and key rotary frequencies')
    q_offsets = packed_seq_params.cu_seqlens_q_padded
    if q_offsets is None:
        q_offsets = packed_seq_params.cu_seqlens_q
    k_offsets = packed_seq_params.cu_seqlens_kv_padded
    if k_offsets is None:
        k_offsets = packed_seq_params.cu_seqlens_kv
    query = apply_rotary_pos_emb_absolute(query, q_freqs, config=config, cu_seqlens=q_offsets)
    key = apply_rotary_pos_emb_absolute(key, k_freqs, config=config, cu_seqlens=k_offsets)
    mark('qsa.core.enter',layer=phase_layer)
    result = qsa_core_with_aux(core_attention=attention.core_attention, indexer=attention.indexer,
                                selection=selection, hidden_states=hidden_states,
                                rotary_pos_emb=rotary_pos_emb, query=query, key=key, value=value,
                                attention_mask=attention_mask, packed_seq_params=packed_seq_params,
                                segment_lengths=segment_lengths, valid_lengths=valid_lengths,
                                attn_mask_type=attention.attn_mask_type, mtp=mtp, query_chunk=query_chunk,
                                phase_layer=phase_layer)
    mark('qsa.core.exit',layer=phase_layer)
    context = result.attention_output.reshape(result.attention_output.shape[0], 1, -1)
    if gate is not None:
        context = attention._apply_output_gate(context, gate)
    output, bias = attention.linear_proj(context)
    return QSAAttentionResult(output, bias, result.kl_sum, result.valid_queries, result.pruned_queries)


class FlashNextQSAAttention(QwenSparseSelfAttention):
    """Native-constructed attention whose output explicitly contains its KL."""

    def forward(self, hidden_states, attention_mask, *, rotary_pos_emb=None,
                packed_seq_params=None, segment_lengths=None, valid_lengths=None,
                mtp=False, query_chunk=64, **kwargs):
        if any(value is not None for value in kwargs.values()):
            raise ValueError('Flash-Next QSA training does not support inference or extra attention options')
        if segment_lengths is None:
            raise ValueError('Flash-Next QSA requires explicit document boundaries')
        result = qsa_attention_forward(self, hidden_states, attention_mask, rotary_pos_emb,
                                       packed_seq_params, segment_lengths, valid_lengths=valid_lengths,
                                       mtp=mtp, query_chunk=query_chunk)
        # Keep the module output visible to FSDP/autograd's tensor traversal.
        return result.output, result.bias, result.kl_sum
