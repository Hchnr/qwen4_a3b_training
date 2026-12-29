"""Differentiable QSA indexer projections for packed, CP=TP=1 sequences.

This module does not attach itself to the native attention layer.  It reuses
that layer's projection and norm modules so their weights have one owner.
Frequencies must already be the per-token absolute multimodal RoPE frequencies
used by the attention forward.  No gradient is sent to the trunk hidden state.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class IndexerFeatures:
    queries: torch.Tensor
    # Each element contains only complete, real blocks of one document.
    keys: tuple[torch.Tensor, ...]


def _rotate_absolute(x, frequencies, *, interleaved=False, in_fp32=False):
    """Apply the pinned absolute-frequency rotary transform to [N,H,D]."""
    if x.ndim != 3 or frequencies.ndim != 2 or x.shape[0] != frequencies.shape[0]:
        raise ValueError("expected [T,H,D] and per-token frequencies [T,R]")
    rot_dim = frequencies.shape[1]
    if rot_dim > x.shape[-1] or rot_dim % 2:
        raise ValueError("rotary width must be even and at most head dimension")
    original_dtype = x.dtype
    if in_fp32:
        x = x.float()
    part, tail = x[..., :rot_dim], x[..., rot_dim:]
    if interleaved:
        rotated = torch.stack((-part[..., 1::2], part[..., ::2]), dim=-1).flatten(-2)
    else:
        left, right = part.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
    cos = frequencies.cos().to(part.dtype).unsqueeze(1)
    sin = frequencies.sin().to(part.dtype).unsqueeze(1)
    return torch.cat((part * cos + rotated * sin, tail), dim=-1).to(original_dtype)


def project_indexer_features(indexer, hidden_states, frequencies, segment_lengths, *,
                             valid_lengths=None):
    """Build live Q and K tensors with the pinned indexer's trainable modules.

    Inputs are flattened THD [T,hidden], [T,rot_dim].  Segment lengths cover
    physical tokens, and valid lengths exclude padding. K is averaged in FP32
    before its norm and rotated at each complete block's first actual token.
    The caller must unfreeze the indexer before optimizer/FSDP registration.
    """
    lengths = tuple(segment_lengths)
    valid = tuple(valid_lengths) if valid_lengths is not None else lengths
    if (hidden_states.ndim != 2 or frequencies.ndim != 2
            or hidden_states.shape[0] != frequencies.shape[0]
            or hidden_states.device != frequencies.device):
        raise ValueError("expected aligned hidden states and absolute frequencies")
    if (not lengths or len(lengths) != len(valid)
            or any(type(n) is not int or n < 0 for n in lengths + valid)
            or any(v > n for v, n in zip(valid, lengths))
            or sum(lengths) != hidden_states.shape[0]):
        raise ValueError("invalid packed segment lengths")
    heads, kv_heads, dim, block = (indexer.n_heads, indexer.kv_heads,
                                    indexer.head_dim, indexer.compress_ratio)
    if any(type(n) is not int or n <= 0 for n in (heads, kv_heads, dim, block)) or kv_heads != 1:
        raise ValueError("indexer requires positive geometry and one key head")

    projected = indexer.index_qk_proj(hidden_states.detach().unsqueeze(1))
    if isinstance(projected, tuple):
        projected, _ = projected
    if projected.shape != (hidden_states.shape[0], 1, (heads + 1) * dim):
        raise ValueError("unexpected indexer projection shape")
    projected = projected.squeeze(1)
    q, raw_keys = torch.split(projected, (heads * dim, dim), dim=-1)
    q = indexer.q_layernorm(q.reshape(-1, dim)).reshape(-1, heads, dim)
    q = _rotate_absolute(q, frequencies, interleaved=indexer.rotary_interleaved,
                         in_fp32=indexer.config.apply_rotary_pos_emb_in_fp32)
    all_keys, offset = [], 0
    for physical, real in zip(lengths, valid):
        nblocks = real // block
        # The pinned implementation always pools in float32, even for FP64.
        raw = raw_keys[offset:offset + nblocks * block]
        pooled = raw.reshape(nblocks, block, dim).float().sum(dim=1).div(block).to(raw.dtype)
        if nblocks:
            pooled = indexer.k_layernorm(pooled)
            positions = offset + torch.arange(nblocks, device=hidden_states.device) * block
            pooled = _rotate_absolute(pooled.unsqueeze(1), frequencies.index_select(0, positions),
                                      interleaved=indexer.rotary_interleaved).squeeze(1)
        all_keys.append(pooled)
        offset += physical
    return IndexerFeatures(q, tuple(all_keys))
