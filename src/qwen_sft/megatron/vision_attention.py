"""FlashAttention for unmasked per-frame attention in the Qwen3.5 visual encoder."""

from functools import partial

import torch


def _packed_frames(build, grid_thw):
    # Bridge constructs one length per frame. Extract the maximum only once,
    # before the layer loop, including when the vision encoder is replayed.
    params = build(grid_thw)
    if (params.qkv_format != "thd" or params.cu_seqlens_q is not params.cu_seqlens_kv
            or params.cu_seqlens_q_padded is not None or params.cu_seqlens_kv_padded is not None):
        raise ValueError("Expected packed Qwen3.5 vision frame offsets without inter-frame padding")
    params.max_seqlen_q = params.max_seqlen_kv = int(params.max_seqlen_q)
    return params


def _per_frame_attention(kernel, query, key, value, attention_mask, *, attn_mask_type,
                         attention_bias, packed_seq_params):
    params = packed_seq_params
    if (attention_mask is not None or attention_bias is not None or attn_mask_type.name != "no_mask"
            or params is None or params.qkv_format != "thd" or query.dtype != torch.bfloat16
            or query.shape != key.shape or query.shape != value.shape or query.shape[1:] != (16, 72)):
        raise ValueError("Vision FlashAttention expects unmasked BF16 frame self-attention [T, 16, 72]")
    return kernel(query, key, value, params.cu_seqlens_q, params.cu_seqlens_kv,
                  max_seqlen_q=params.max_seqlen_q, max_seqlen_k=params.max_seqlen_kv, causal=False)


def enable_vision_flash_attention(models, *, fa3=False):
    if fa3:
        from flash_attn_3.flash_attn_interface import flash_attn_varlen_func
    else:
        from flash_attn import flash_attn_varlen_func

    model, = models
    vision = model.vision_model
    if (vision.config.attention_dropout or getattr(vision.config, "softmax_scale", None) is not None
            or getattr(vision.config, "window_size", None) is not None or len(vision.decoder.layers) != 27):
        raise ValueError("Expected full non-causal frame attention with default scale and no dropout")
    vision.build_packed_seq_params = partial(_packed_frames, vision.build_packed_seq_params)
    for layer in vision.decoder.layers:
        # Preserve TE projections, the original module tree, and FSDP parameter names.
        layer.self_attention.core_attention.forward = partial(_per_frame_attention, flash_attn_varlen_func)
    return models
