"""Explicit QSA core-attention and indexer-loss composition for THD batches.

The pinned upstream forward returns only its attention output.  A project
attention/layer implementation must pass the tensors at its core-attention
boundary and propagate both returned tensors through each checkpoint.  This
module does not register hooks, patch upstream, or enable the training recipe.
"""

from dataclasses import dataclass
import os

import torch

from .qsa_indexer import project_indexer_features
from .qsa_loss import qsa_kl_loss


_DENSE_MODE = None
_PRECAST_MODE = None

def precast_teacher_enabled():
    """Freeze the default-off diagnostic switch on first read."""
    global _PRECAST_MODE
    value = os.environ.get("QWEN_FLASH_QSA_PRECAST_TEACHER", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_FLASH_QSA_PRECAST_TEACHER must be 0 or 1")
    enabled = value == "1"
    if _PRECAST_MODE is None:
        _PRECAST_MODE = enabled
    elif _PRECAST_MODE != enabled:
        raise RuntimeError("QSA teacher precast mode cannot change within a process")
    return enabled


def dense_implicit_enabled():
    """Opt-in mode is fixed at first read and included in run snapshots."""
    global _DENSE_MODE
    value = os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT', '0')
    if value not in ('0', '1'):
        raise ValueError('QWEN_FLASH_QSA_DENSE_IMPLICIT must be 0 or 1')
    enabled = value == '1'
    if _DENSE_MODE is None:
        _DENSE_MODE = enabled
    elif _DENSE_MODE != enabled:
        raise RuntimeError('QSA dense implicit mode cannot change within a process')
    return enabled


@dataclass(frozen=True)
class QSACoreResult:
    attention_output: torch.Tensor
    kl_sum: torch.Tensor
    valid_queries: int
    pruned_queries: int


def selected_blocks_from_native(selection, segment_lengths, valid_lengths, *, block_size, budget, device):
    """Unpack the exact native selection into document-local padded block IDs.

    The native shape-only dense sentinel is accepted only if all real documents
    fit the budget. The native QSASelection path is checked against the packed
    metadata and its byte bitsets; no new top-k is performed here.
    """
    lengths, valid = tuple(segment_lengths), tuple(valid_lengths)
    if (not lengths or len(lengths) != len(valid)
            or any(type(n) is not int or n < 0 for n in lengths + valid)
            or any(v > n for v, n in zip(valid, lengths))
            or type(block_size) is not int or block_size < 1
            or type(budget) is not int or budget < 1):
        raise ValueError('invalid QSA segment or budget metadata')
    total = sum(lengths)
    dense = type(selection).__name__ == '_DenseQSASelection'
    if dense:
        if any(n // block_size > budget for n in valid):
            raise ValueError('shape-only dense selection cannot cover this document')
    else:
        if (selection is None or not hasattr(selection, 'selected_bits')
                or getattr(selection, 'key_doc_ids', None) is not None
                or getattr(selection, 'key_positions', None) is not None
                or getattr(selection, 'cp_layout', None) is not None
                or getattr(selection, 'compress_ratio', None) != block_size):
            raise ValueError('requires a native CP1 QSA selection')
        docs, positions = selection.doc_ids, selection.positions
        if (docs.shape != (1, total) or positions.shape != (1, total)
                or docs.device != device or positions.device != device):
            raise ValueError('native selection must use the same packed THD layout')
        byte_count = selection.bits_per_row
        bits = selection.selected_bits
        if (type(byte_count) is not int or byte_count < 1 or bits.dtype != torch.uint8
                or bits.device != device or bits.numel() != total * byte_count):
            raise ValueError('invalid native selection bitset')
        bits = bits.reshape(total, byte_count)
    result, offset = [], 0
    for doc, (physical, real) in enumerate(zip(lengths, valid)):
        blocks = real // block_size
        width = min(budget, blocks)
        positions = torch.arange(real, device=device)
        counts = ((positions + 1) // block_size).clamp(max=budget)
        if dense:
            ids = torch.arange(width, device=device).expand(real, -1)
            ids = ids.masked_fill(ids >= counts.unsqueeze(1), -1)
        else:
            if (not torch.equal(selection.doc_ids[0, offset:offset + real].long(),
                                torch.full((real,), doc, dtype=torch.long, device=device))
                    or not torch.equal(selection.positions[0, offset:offset + real].long(), positions)):
                raise ValueError('native QSA document IDs or positions do not match the batch')
            block_ids = torch.arange(byte_count * 8, device=device)
            row_bits = bits[offset:offset + real].long()
            selected = ((row_bits[:, block_ids // 8] >> (block_ids % 8)) & 1).bool()
            # This also detects noncausal, stale and otherwise out-of-range bits.
            visible = (positions + 1) // block_size
            if bool((selected & (block_ids.unsqueeze(0) >= visible.unsqueeze(1))).any().item()):
                raise ValueError('native selection contains noncausal block IDs')
            if bool((selected.sum(1) != counts).any().item()):
                raise ValueError('native selection has the wrong block count')
            sentinel = byte_count * 8
            ids = block_ids.expand(real, -1).masked_fill(~selected, sentinel).sort(dim=1).values[:, :width]
            ids = ids.masked_fill(ids == sentinel, -1)
        result.append(ids)
        offset += physical
    return tuple(result)


def qsa_core_with_aux(*, core_attention, indexer, selection, hidden_states, rotary_pos_emb,
                      query, key, value, attention_mask, packed_seq_params,
                      segment_lengths, valid_lengths=None, attn_mask_type=None,
                      attention_bias=None, mtp=False, query_chunk=64):
    """Call native attention, returning its output and the auxiliary KL explicitly.

    Inputs are from the packed Qwen3VLSelfAttention core boundary. Only THD,
    TP=CP=1 and batch-one physical layout are accepted. The core's registered
    selection is passed explicitly and re-registered on each invocation,
    including checkpoint replay. A checkpoint closure must capture the
    selection belonging to this microbatch, return
    ``(result.attention_output, result.kl_sum)`` and must not stash KL in hooks.
    """
    lengths = tuple(segment_lengths)
    valid = tuple(valid_lengths) if valid_lengths is not None else lengths
    if (hidden_states.ndim != 3 or hidden_states.shape[1] != 1
            or hidden_states.shape[0] != sum(lengths)
            or query.ndim != 3 or key.ndim != 3 or value.ndim != 3
            or query.shape[0] != hidden_states.shape[0]
            or key.shape[0] != query.shape[0] or value.shape[0] != query.shape[0]
            or packed_seq_params is None or packed_seq_params.qkv_format != 'thd'):
        raise ValueError('QSA auxiliary bridge requires packed THD batch-one tensors')
    if (getattr(packed_seq_params, 'local_cp_size', None) not in (None, 1)
            or getattr(indexer.config, 'context_parallel_size', 1) != 1
            or getattr(indexer.config, 'tensor_model_parallel_size', 1) != 1):
        raise ValueError('QSA auxiliary bridge requires TP=CP=1')
    if any(not p.requires_grad for p in indexer.parameters()):
        raise ValueError('QSA indexer must be unfrozen before optimizer registration')
    freqs = rotary_pos_emb[0] if isinstance(rotary_pos_emb, tuple) else rotary_pos_emb
    if (freqs is None or freqs.ndim != 4 or freqs.shape[:3] != (query.shape[0], 1, 1)):
        raise ValueError('expected the native per-token absolute RoPE frequencies')
    if indexer.token_budget % indexer.compress_ratio:
        raise ValueError('indexer budget must contain complete blocks')
    # Exact upstream singleton required: never infer dense selection from length.
    dense_implicit = False
    if dense_implicit_enabled():
        from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import _DENSE_QSA_SELECTION
        dense_implicit = selection is _DENSE_QSA_SELECTION
    ids = selected_blocks_from_native(
        selection, lengths, valid, block_size=indexer.compress_ratio,
        budget=indexer.token_budget // indexer.compress_ratio, device=query.device)
    from .mfu_runtime import observe_core_backend, record_qsa
    observation = record_qsa(indexer, ids, valid, block_size=indexer.compress_ratio,
                             mtp=mtp, query_chunk=query_chunk, query=query, selection=selection)
    core_attention.set_selection(selection)
    with observe_core_backend(observation, core_attention):
        output = core_attention(query, key, value, attention_mask, attn_mask_type=attn_mask_type,
                                attention_bias=attention_bias, packed_seq_params=packed_seq_params)
    features = project_indexer_features(indexer, hidden_states.squeeze(1), freqs[:, 0, 0],
                                        lengths, valid_lengths=valid)
    # Apply only to the native dense sentinel; all other selection paths are original.
    precast_kwargs = {"precast_teacher": True} if dense_implicit and precast_teacher_enabled() else {}
    stats = qsa_kl_loss(features.queries, list(features.keys), query, key, lengths,
                        valid_lengths=valid, block_size=indexer.compress_ratio,
                        budget_blocks=indexer.token_budget // indexer.compress_ratio,
                        query_chunk=query_chunk, mtp=mtp,
                        selected_block_ids=None if dense_implicit else list(ids),
                        dense_implicit=dense_implicit,
                        attention_scale=getattr(core_attention, 'softmax_scale', None),
                        **precast_kwargs)
    return QSACoreResult(output, stats.loss_sum, stats.valid_queries, stats.pruned_queries)
