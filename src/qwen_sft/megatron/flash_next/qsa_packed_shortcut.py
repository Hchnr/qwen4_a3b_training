"""Prove the packed main-attention all-blocks shortcut from validated THD offsets.

The differentiable KL indexer is not skipped. The proof assumes the project-owned
THD offsets are immutable between validation and use. Identity and tensor version
checks catch ordinary PyTorch in-place changes, but not `.data` or external/raw
pointer writes. This is not a validation boundary for untrusted tensors.
"""

import os


def packed_shortcut_enabled():
    value = os.environ.get('QWEN_FLASH_QSA_PACKED_SHORTCUT', '0')
    if value not in ('0', '1'):
        raise ValueError('QSA packed shortcut must be 0 or 1')
    return value == '1'


def bind_validated_offsets(packed, lengths):
    q, kv = packed.cu_seqlens_q, packed.cu_seqlens_kv
    try:
        proof = (tuple(lengths), q, q._version, kv, kv._version)
    except RuntimeError:  # inference tensors lack a version counter
        return
    packed._flash_validated_qsa_offsets = proof


def all_blocks_selected(packed, lengths, indexer, config):
    if getattr(config, 'qsa_force_sparse', False):
        return False
    try:
        proof = packed._flash_validated_qsa_offsets
        q, kv = packed.cu_seqlens_q, packed.cu_seqlens_kv
        ratio, topk = indexer.compress_ratio, indexer.block_topk
        return (proof[0] == tuple(lengths) and proof[1] is q and proof[2] == q._version
                and proof[3] is kv and proof[4] == kv._version
                and packed.cu_seqlens_q_padded is None and packed.cu_seqlens_kv_padded is None
                and type(ratio) is int and ratio > 0 and type(topk) is int and topk > 0
                and bool(lengths) and all(type(n) is int and n > 0 and n // ratio <= topk for n in lengths))
    except (AttributeError, IndexError, RuntimeError, TypeError):
        return False
