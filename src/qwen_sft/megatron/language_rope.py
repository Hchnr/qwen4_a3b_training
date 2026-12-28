"""Packed BF16 partial mRoPE for dense Qwen3.5/Qwen3.8 language Q/K with native per-token angles."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .vision_rope import _Angles


@triton.jit
def _partial_rope(X, COS, SIN, Y, st, sh, sd, HEADS: tl.constexpr, BACKWARD: tl.constexpr):
    # Four heads per program, one row per token. The native noninterleaved
    # rotation pairs lanes 0..31 and 32..63 and passes lanes 64..255 through.
    t = tl.program_id(0)
    h = tl.program_id(1) * 4 + tl.arange(0, 4)
    d = tl.arange(0, 256)
    p = d ^ 32
    offset = t * st + h[:, None] * sh
    x = tl.load(X + offset + d[None, :] * sd).to(tl.float32)
    paired = tl.load(X + offset + p[None, :] * sd, d[None, :] < 64, other=0).to(tl.float32)
    c = tl.load(COS + t * 64 + d, d < 64, other=0).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    if BACKWARD:
        sin_index = p
        negative = d >= 32
    else:
        sin_index = d
        negative = d < 32
    s = tl.load(SIN + t * 64 + sin_index, d < 64, other=0).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    # Match eager BF16 mul, mul, add (incl. the cross lane's sine in the VJP).
    a = (x * c[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    b = (paired * s[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    rotated = a + tl.where(negative[None, :], -b, b)
    value = tl.where(d[None, :] < 64, rotated, x).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Y + (t * HEADS + h[:, None]) * 256 + d[None, :], value)


def _rotate(x, cos, sin, backward):
    tokens, heads, _ = x.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _partial_rope[(tokens, heads // 4)](
        x, cos, sin, out, *x.stride(), heads, backward, num_warps=4, enable_fp_fusion=False,
    )
    return out


class _LanguageRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(x, cos, sin, False)

    @staticmethod
    def backward(ctx, dy):
        return _rotate(dy, *ctx.saved_tensors, True), None, None


@torch.compiler.disable
def _run(x, freqs, angles):
    angles.calls += 1
    return _LanguageRotation.apply(x, *angles.get(freqs))


def mark_language_absolute_rope(models):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention

    model, = models
    attention = [m for m in model.language_model.modules() if isinstance(m, Qwen3VLSelfAttention)]
    vision_configs = {id(m.config) for m in model.vision_model.modules() if hasattr(m, "config")}
    decoder_layers = getattr(getattr(model.language_model, "decoder", None), "layers", None)
    expected = len(decoder_layers) // 8 if decoder_layers is not None else 8
    if len(attention) != expected or not attention:
        raise ValueError(f"Expected {expected} dense Qwen language full-attention modules")
    for module in attention:
        cfg = module.config
        heads = getattr(cfg, "num_attention_heads", None)
        if (id(cfg) in vision_configs or heads not in (16, 24)
                or (heads, getattr(cfg, "num_query_groups", None), getattr(cfg, "kv_channels", None)) != (heads, 4, 256)
                or list(cfg.mrope_section) != [11, 11, 10] or cfg.context_parallel_size != 1
                or cfg.apply_rotary_pos_emb_in_fp32 or cfg.apply_rope_fusion or cfg.rotary_interleaved):
            raise ValueError("Expected a separate BF16 CP1 dense Qwen language configuration with partial mRoPE")
        cfg._qwen35_language_absolute_rope = True
    return models


def _dispatch(native, angles, t, freqs, config, cu_seqlens=None):
    if (getattr(config, "_qwen35_language_absolute_rope", False) and cu_seqlens is not None
            and t.is_cuda and t.dtype == torch.bfloat16 and t.ndim == 3 and t.shape[1:] in ((4, 256), (16, 256), (24, 256))
            and t.shape[0] and freqs.shape == (t.shape[0], 1, 1, 64) and freqs.dtype == torch.float32
            and freqs.device == t.device and not freqs.requires_grad and not freqs.is_inference()
            and not torch.is_inference_mode_enabled()):
        return _run(t, freqs, angles)
    return native(t, freqs, config=config, cu_seqlens=cu_seqlens)


@contextmanager
def fused_language_absolute_rope():
    from megatron.bridge.models.qwen.qwen3.modeling import attention

    angles = _Angles()
    dispatch = partial(_dispatch, attention.apply_rotary_pos_emb_absolute, angles)
    with patch.object(attention, "apply_rotary_pos_emb_absolute", dispatch):
        yield
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(f"[language-rope] calls={angles.calls} trig_tables={angles.tables}", flush=True)
