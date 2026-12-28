"""Reuse selected BF16 GDN input GEMMs during Megatron layer checkpoint replay."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import torch

from .fc2_replay import checkpoint_values, projection_checkpoint_cache


@dataclass
class _Call:
    module: torch.nn.Module
    values: dict
    replay: bool
    seen_gemm: bool = False


_active = ContextVar("qwen35_gdn_input_gemm", default=None)


@torch.compiler.disable
def _projection_forward(module, native, *args, **kwargs):
    values = checkpoint_values.get()
    if values is None:
        return native(*args, **kwargs)
    # TE disables grad inside its own autograd Function even during replay.
    # Snapshot grad mode before entering that Function.
    call = _Call(module, values, torch.is_grad_enabled())
    token = _active.set(call)
    try:
        result = native(*args, **kwargs)
        if not call.seen_gemm:
            raise RuntimeError("GDN input projection bypassed the pinned TE GEMM")
        return result
    finally:
        _active.reset(token)


def _gemm(native, *args, **kwargs):
    call = _active.get()
    if call is None:
        return native(*args, **kwargs)
    if len(args) != 2:
        raise RuntimeError("Unexpected TE input GEMM argument list")
    weight, x = args
    # TE's LayerNormLinear is allowed to preserve the singleton batch axis.
    if (call.seen_gemm or weight.ndim != 2 or x.ndim not in (2, 3)
            or (x.ndim == 3 and x.shape[1] != 1) or x.shape[-1] != weight.shape[1]
            or weight.dtype != torch.bfloat16 or x.dtype != torch.bfloat16
            or kwargs.get("out_dtype") != torch.bfloat16 or kwargs.get("layout", "TN") != "TN"
            or any(kwargs.get(k) is not None for k in ("bias", "out", "quantization_params", "ub", "ub_type", "extra_output"))
            or any(kwargs.get(k) for k in ("grad", "gelu", "accumulate", "bulk_overlap"))):
        raise RuntimeError("Unsupported GDN input projection GEMM in checkpoint")
    call.seen_gemm = True
    if call.replay:
        if call.module not in call.values:
            raise RuntimeError("Missing GDN input GEMM for this checkpoint")
        saved = call.values[call.module]
        if saved is None:  # A second backward through a retained graph can replay normally.
            return native(weight, x, **kwargs)
        output, version, input_shape, weight_shape = saved
        if output._version != version:
            raise RuntimeError("Cached GDN input projection was modified in place")
        call.values[call.module] = None
        if x.shape != input_shape or weight.shape != weight_shape or output.device != x.device:
            raise RuntimeError("GDN checkpoint GEMM geometry changed")
        return output, None, None, None
    if call.module in call.values:
        raise RuntimeError("GDN input projection called twice within the same checkpoint")
    result = native(weight, x, **kwargs)
    output, bias_grad, gelu_input, extra = result
    if output.dtype != torch.bfloat16 or any(t is not None and t.numel() for t in (bias_grad, gelu_input, extra)):
        raise RuntimeError("Unexpected GDN checkpoint GEMM outputs")
    saved = output.detach()
    call.values[call.module] = (saved, saved._version, x.shape, weight.shape)
    return result


def configure_gdn_input_replay(models, *, positions):
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

    model, = models
    layers = model.language_model.decoder.layers
    if len(layers) not in (64, 128):
        raise ValueError("Expected the complete dense Qwen3.5/Qwen3.8 decoder")
    for index in positions:
        mixer = getattr(layers[index], "self_attention", None)
        if type(mixer) is not GatedDeltaNet:
            raise ValueError(f"Expected GatedDeltaNet at decoder position {index}")
        proj = mixer.in_proj
        hidden = layers[index].config.hidden_size
        if (type(proj) is not TELayerNormColumnParallelLinear
                or proj.weight.shape != (getattr(mixer, "in_proj_dim", proj.weight.shape[0]), hidden)
                or proj.normalization != "RMSNorm" or proj.use_bias or proj.tp_size != 1
                or proj.fwd_ln_sm_margin != proj.inf_ln_sm_margin):
            raise ValueError(f"Expected native TP1 GDN RMSNorm plus bias-free input projection at {index}")
        proj.forward = partial(_projection_forward, proj, proj.forward)
    return models


@contextmanager
def gdn_input_checkpoint_cache():
    from transformer_engine.pytorch.module import layernorm_linear

    native = layernorm_linear.general_gemm
    with projection_checkpoint_cache(), patch.object(layernorm_linear, "general_gemm", partial(_gemm, native)):
        yield
