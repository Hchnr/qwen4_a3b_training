"""Keep native TE vision attention forward and use Hopper FA3 for its backward."""

from functools import partial
import math
from types import SimpleNamespace
from unittest.mock import patch

import torch


_SCALE = 72 ** -0.5


def _same_offsets(cu, other):
    return other is cu or (other is not None and other.data_ptr() == cu.data_ptr()
                           and other.shape == cu.shape and other.stride() == cu.stride())


def _bf16_vision_args(args):
    cu = args.cu_seqlens_q
    return (
        args.dropout_p == 0 and args.attn_mask_type == "padding" and args.attn_bias_type == "no_bias"
        and args.softmax_type == "vanilla" and args.window_size in (None, (-1, -1))
        and not (args.fp8 or args.deterministic or args.use_FAv2_bwd)
        and args.max_seqlen_q == args.max_seqlen_kv and args.max_seqlen_q > 0
        and math.isclose(args.attn_scale, _SCALE, rel_tol=1e-7)
        and cu is not None and cu.is_cuda and cu.dtype == torch.int32 and cu.ndim == 1 and cu.is_contiguous()
        and all(_same_offsets(cu, other) for other in (
            args.cu_seqlens_kv, args.cu_seqlens_q_padded, args.cu_seqlens_kv_padded,
        ))
    )


class _NativeForwardFA3Backward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, offset, args, native, fa3_backward):
        if (not _bf16_vision_args(args) or not args.is_training or bias is not None or offset is not None
                or args.return_max_logit or args.packed_qkv is not None or args.packed_kv is not None
                or any(t is None or not t.is_cuda or t.ndim != 3 or t.shape[1:] != (16, 72)
                       or t.dtype != torch.bfloat16 for t in (q, k, v))):
            raise RuntimeError("Expected TE BF16 vision THD attention with no dropout, bias or frame padding")
        ctx.fa3_backward = fa3_backward
        return native.forward(ctx, q, k, v, bias, offset, args)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        args = ctx.backward_objects
        args.grad_output = dy
        args.setup_saved_tensors(ctx)
        ctx.backward_objects = None
        q, k, v, out, stats = args.q, args.k, args.v, args.out, args.softmax_stats
        if (args.o_format != "thd" or args.qkv_layout != "thd_thd_thd"
                or any(t is None or t.shape != dy.shape or t.stride(-1) != 1 for t in (q, k, v, out))
                or stats is None or stats.dtype != torch.float32 or stats.shape != (*q.shape[:2], 1)):
            raise RuntimeError("Expected native vision [T,16,72] and cuDNN FP32 [T,16,1] logsumexp")
        lse = stats.squeeze(-1).transpose(0, 1).contiguous()
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        ctx.fa3_backward(
            dy, q, k, v, out, lse, cu_seqlens_q=args.cu_seqlens_q, cu_seqlens_k=args.cu_seqlens_kv,
            max_seqlen_q=args.max_seqlen_q, max_seqlen_k=args.max_seqlen_kv,
            dq=dq, dk=dk, dv=dv, softmax_scale=args.attn_scale, is_causal=False, deterministic=False,
        )
        return dq, dk, dv, None, None, None, None, None


@torch.compiler.disable
def _gradient_forward(backends, fa3_backward, native, *args, **kwargs):
    # Restrict the override to the one synchronous eager native vision call.
    # Native forward still owns its dispatch, RNG, output and saved tensors.
    original = backends.FusedAttnFunc
    calls = 0

    def apply(*fused_args):
        nonlocal calls
        calls += 1
        return _NativeForwardFA3Backward.apply(*fused_args, original, fa3_backward)

    with patch.object(backends, "FusedAttnFunc", SimpleNamespace(apply=apply)):
        result = native(*args, **kwargs)
    if calls != 1:
        raise RuntimeError(f"Expected one cuDNN vision forward, observed {calls}")
    return result


def _forward(core, fa3_backward, backends, native, *args, **kwargs):
    if not core.training or not torch.is_grad_enabled():
        return native(*args, **kwargs)
    return _gradient_forward(backends, fa3_backward, native, *args, **kwargs)


def enable_vision_fa3_backward(models):
    from flash_attn_3.flash_attn_interface import _flash_attn_backward
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    (model,) = models
    vision = model.vision_model
    layers = vision.decoder.layers
    if (len(layers) != 27 or vision.config.attention_dropout or vision.config.hidden_dropout
            or getattr(vision.config, "softmax_scale", None) is not None
            or getattr(vision.config, "window_size", None) is not None
            or any(type(layer.self_attention.core_attention) is not TEDotProductAttention for layer in layers)):
        raise ValueError("Expected 27 native Qwen3.5 vision layers with no attention or hidden dropout")
    for layer in layers:
        core = layer.self_attention.core_attention
        core.forward = partial(_forward, core, _flash_attn_backward, backends, core.forward)
    return models
