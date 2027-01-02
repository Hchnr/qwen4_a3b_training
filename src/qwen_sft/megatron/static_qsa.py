"""Hopper Qwen4 packed QSA path. No changes to the native indexer or dense bypass."""

from functools import lru_cache

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


@lru_cache(maxsize=1)
def _static_flex():
    return torch.compile(flex_attention, dynamic=False, fullgraph=True)


def _mask(doc, pos, bits):
    def mask_mod(b, h, i, j):
        qp = pos[i]
        kp = pos[j]
        byte = bits[i, kp >> 5].to(torch.int32)
        selected = ((byte >> ((kp >> 2) & 7)) & 1) == 1
        tail = kp >= ((qp + 1) & -4)
        return (doc[i] == doc[j]) & (kp <= qp) & (tail | selected)

    return mask_mod


def fast_flex(self, query, key, value, selection, is_thd):
    if not (is_thd and query.ndim == 3 and query.shape[1:] == (16, 256)
            and query.size(0) % 128 == 0 and key.shape == value.shape == (query.size(0), 2, 256)
            and selection.compress_ratio == 4 and selection.key_doc_ids is None
            and selection.key_positions is None and selection.positions.dtype == torch.int32
            and query.dtype == torch.bfloat16):
        raise ValueError("Expected packed Qwen4-35B A3B BF16 QSA without context parallelism")
    scale = self.softmax_scale
    length, heads, dim = query.shape
    # The original row width depends on the longest document. Pad to the physical
    # pack width so that a new batch with other document boundaries reuses the graph.
    raw_bits = selection.selected_bits.view(length, -1)
    width = (length + 31) // 32
    bits = torch.nn.functional.pad(raw_bits, (0, width - raw_bits.size(1)))
    mask = _mask(selection.doc_ids[0], selection.positions[0], bits)
    blocks = create_block_mask(mask, 1, None, length, length, device=query.device, _compile=True)
    out = _static_flex()(
        query[None].transpose(1, 2).contiguous(),
        key[None].transpose(1, 2).contiguous(),
        value[None].transpose(1, 2).contiguous(),
        scale=scale, enable_gqa=True, block_mask=blocks,
        kernel_options={"bwd_num_warps": 8, "bwd_num_stages": 2, "fwd_num_warps": 4, "fwd_num_stages": 2},
    )
    return out.transpose(1, 2).reshape(length, heads * dim)
