"""Absolute-frequency RoPE for the packed Qwen3.5 vision tower."""

from contextlib import contextmanager
from functools import partial
import logging
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(X, COS, SIN, Y, tokens, sx0, sx1, sx2,
            HEADS: tl.constexpr, DIM: tl.constexpr, INTERLEAVED: tl.constexpr,
            BACKWARD: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.arange(0, HEADS)
    d = tl.arange(0, BLOCK_D)
    if INTERLEAVED:
        partner = d ^ 1
        first = (d % 2) == 0
    else:
        first = d < DIM // 2
        partner = tl.where(first, d + DIM // 2, d - DIM // 2)

    valid = (t[:, None] < tokens) & (d[None, :] < DIM)
    base = t[:, None, None] * sx0 + h[None, :, None] * sx1
    x = tl.load(X + base + d[None, None, :] * sx2, valid[:, None, :], other=0).to(tl.float32)
    paired = tl.load(X + base + partner[None, None, :] * sx2, valid[:, None, :], other=0).to(tl.float32)
    c = tl.load(COS + t[:, None] * DIM + d[None, :], valid, other=0)
    if BACKWARD:
        # The transpose uses the other output lane's sine, even when a
        # caller supplies different angles for the two lanes of one pair.
        s = tl.load(SIN + t[:, None] * DIM + partner[None, :], valid, other=0)
        neg = ~first
    else:
        s = tl.load(SIN + t[:, None] * DIM + d[None, :], valid, other=0)
        neg = first
    signed = tl.where(neg[None, None, :], -paired, paired)
    y = x * c[:, None, :] + signed * s[:, None, :]
    out = (t[:, None, None] * HEADS + h[None, :, None]) * DIM + d[None, None, :]
    tl.store(Y + out, y, valid[:, None, :])


def _apply_rotation(x, cos, sin, interleaved, backward):
    tokens, heads, dim = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _rotate[(triton.cdiv(tokens, 2),)](
        x, cos, sin, out, tokens, *x.stride(), heads, dim, interleaved, backward,
        2, triton.next_power_of_2(dim), num_warps=4, enable_fp_fusion=False,
    )
    return out


class _Angles:
    """Share trig results across Q/K and vision layers on the same compute stream."""

    def __init__(self):
        self.calls = 0
        self.tables = 0
        self.frequency = None
        self.key = None
        self.trig = None

    def get(self, freqs):
        # Use native PyTorch trigonometry for the exact upstream FP32 values.
        # Bound the cache to one pack. Check both mutation and CUDA stream.
        key = (freqs._version, torch.cuda.current_stream(freqs.device).cuda_stream if freqs.is_cuda else None)
        if self.frequency is not freqs or self.key != key:
            self.tables += 1
            self.trig = freqs.cos().contiguous(), freqs.sin().contiguous()
            self.frequency, self.key = freqs, key
        return self.trig


class _VisionRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, freqs, interleaved, angles):
        ctx.save_for_backward(freqs)
        ctx.interleaved = interleaved
        ctx.angles = angles
        return _apply_rotation(x, *angles.get(freqs), interleaved, False)

    @staticmethod
    def backward(ctx, dy):
        freqs, = ctx.saved_tensors
        return _apply_rotation(dy, *ctx.angles.get(freqs), ctx.interleaved, True), None, None, None


@torch.compiler.disable
def _run(x, freqs, interleaved, angles):
    angles.calls += 1
    return _VisionRotation.apply(x, freqs, interleaved, angles)


def mark_vision_absolute_rope(models):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention

    model, = models
    layers = model.vision_model.decoder.layers
    if len(layers) != 27:
        raise ValueError("Expected the 27 Qwen3.5-9B vision blocks")
    language_configs = {id(m.config) for m in model.language_model.modules() if hasattr(m, "config")}
    for layer in layers:
        attn = layer.self_attention
        cfg = attn.config
        if (not isinstance(attn, Qwen3VLSelfAttention) or id(cfg) in language_configs
                or (cfg.num_attention_heads, cfg.kv_channels) != (16, 72)
                or not cfg.apply_rotary_pos_emb_in_fp32 or cfg.apply_rope_fusion):
            raise ValueError("Expected the separate FP32 absolute-RoPE Qwen3.5 vision configuration")
        cfg._qwen35_fused_vision_absolute_rope = True
    return models


def _dispatch(native, angles, t, freqs, config, cu_seqlens=None):
    if (getattr(config, "_qwen35_fused_vision_absolute_rope", False) and cu_seqlens is not None
            and t.is_cuda and t.dtype == torch.bfloat16 and t.ndim == 3 and t.shape[1:] == (16, 72)
            and t.shape[0] > 0 and freqs.shape == (t.shape[0], 1, 1, 72)
            and freqs.dtype == torch.float32 and freqs.device == t.device and not freqs.requires_grad
            and not torch.is_inference_mode_enabled() and not freqs.is_inference()):
        return _run(t, freqs, config.rotary_interleaved, angles)
    return native(t, freqs, config=config, cu_seqlens=cu_seqlens)


@contextmanager
def fused_vision_absolute_rope():
    from megatron.bridge.models.qwen.qwen3.modeling import attention

    angles = _Angles()
    dispatch = partial(_dispatch, attention.apply_rotary_pos_emb_absolute, angles)
    with patch.object(attention, "apply_rotary_pos_emb_absolute", dispatch):
        yield
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        logging.getLogger(__name__).info("Fused vision absolute RoPE calls=%d trig_tables=%d", angles.calls, angles.tables)
