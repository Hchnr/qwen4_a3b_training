"""Rebuild a zero-dropout mixer's terminal linear and residual backward without redoing its GEMM."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import torch


@dataclass
class _Replay:
    layer: object = None
    saved: torch.Tensor | None = None
    version: int = 0
    replay: bool = False
    complete: bool = False
    projected: torch.Tensor | None = None
    residual_sum: torch.Tensor | None = None
    residual_version: int = 0
    projected_version: int = 0
    output_shape: tuple = ()
    gemms: int = 0


_checkpoint = ContextVar("qwen35_terminal_checkpoint", default=None)
_in_gemm = ContextVar("qwen35_terminal_linear", default=None)


def _same_storage(a, b):
    return (a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype
            and a.device == b.device and a.stride() == b.stride() and a.storage_offset() == b.storage_offset()
            and torch._C._is_alias_of(a, b))


def _scoped_checkpoint(native, fn, *args, **kwargs):
    state = _Replay()

    def run(*inputs):
        if state.complete:  # Repeated backward with retain_graph=True uses the native replay.
            token = _checkpoint.set(None)
            try:
                return fn(*inputs)
            finally:
                _checkpoint.reset(token)
        state.replay = torch.is_grad_enabled()
        token = _checkpoint.set(state)
        try:
            result = fn(*inputs)
            if state.layer is not None:
                output = result[0] if isinstance(result, tuple) else result
                if (not _same_storage(output, state.residual_sum)
                        or state.residual_sum._version != state.residual_version):
                    raise RuntimeError("Mixer residual must be the final output of its own native checkpoint")
                if state.replay:
                    if state.gemms != 1 or not _same_storage(output, state.saved):
                        raise RuntimeError("Terminal replay did not return the saved native checkpoint value")
                    state.saved = None
                    state.complete = True
                else:
                    # Same storage as the native checkpoint result handed to the following FFN.
                    state.saved = output.detach()
                    state.version = state.saved._version
                state.residual_sum = None
            return result
        finally:
            _checkpoint.reset(token)

    return native(run, *args, **kwargs)


class _ResidualGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, folded, residual):
        # folded already contains the original BF16 residual sum. TE owns the
        # native affine backward, and zero-dropout add has identity adjoints.
        return folded

    @staticmethod
    def backward(ctx, dy):
        return dy, dy


def _gemm(native, *args, **kw):
    state = _in_gemm.get()
    if state is None:
        return native(*args, **kw)
    if len(args) != 2:
        raise RuntimeError("Unexpected terminal TE GEMM arguments")
    weight, x = args
    if (state.gemms or weight.ndim != 2 or x.ndim not in (2, 3) or x.shape[-1] != weight.shape[1]
            or weight.dtype != torch.bfloat16 or x.dtype != weight.dtype or kw.get("out_dtype") != weight.dtype
            or kw.get("layout", "TN") != "TN" or kw.get("alpha", 1) != 1 or kw.get("beta") not in (None, 0)
            or any(kw.get(k) is not None for k in ("out", "bias", "ub", "ub_type", "extra_output", "quantization_params", "gelu_in"))
            or any(kw.get(k) for k in ("grad", "accumulate", "bulk_overlap", "gelu"))):
        raise RuntimeError("Expected one ordinary BF16 terminal GEMM with no epilogue")
    if not state.replay:
        if state.output_shape:
            raise RuntimeError("Expected exactly one forward terminal GEMM")
        outputs = native(*args, **kw)
        result = outputs[0]
        if not result.is_contiguous() or result.dtype != x.dtype or result.shape != (*x.shape[:-1], weight.shape[0]):
            raise RuntimeError("Unexpected terminal GEMM output geometry")
        state.output_shape = tuple(result.shape)
        return outputs
    if state.output_shape != (*x.shape[:-1], weight.shape[0]):
        raise RuntimeError("Terminal GEMM layout changed on replay")
    if state.saved._version != state.version or state.saved.device != x.device:
        raise RuntimeError("Native checkpoint output changed before replay")
    state.gemms += 1
    return state.saved.view(state.output_shape), None, None, None


@torch.compiler.disable
def _project(layer, module, native, *args, **kwargs):
    state = _checkpoint.get()
    if state is None:
        return native(*args, **kwargs)
    mixer = layer.self_attention
    hooks = torch.nn.modules.module
    if (module._forward_hooks or mixer._forward_hooks or module._backward_hooks or mixer._backward_hooks
            or hooks._global_forward_hooks or hooks._global_backward_hooks):
        raise RuntimeError("A terminal mixer/projection hook could consume an intermediate during replay")
    if state.projected is not None or (state.layer is not None and state.layer is not layer):
        raise RuntimeError("Expected only one terminal mixer per native checkpoint")
    if state.replay and (state.layer is not layer or state.saved is None):
        raise RuntimeError("No original terminal residual for this checkpoint")
    state.layer = layer
    token = _in_gemm.set(state)
    try:
        output, bias = native(*args, **kwargs)
    finally:
        _in_gemm.reset(token)
    if not state.output_shape or bias is not None:
        raise RuntimeError("Expected one native BF16 terminal GEMM with no output bias")
    if state.replay and not _same_storage(output, state.saved):
        raise RuntimeError("TE terminal projection must expose the folded result without transforming it")
    state.projected = output
    state.projected_version = output._version
    return output, bias


@torch.compiler.disable
def _bda(layer, native, training, fused):
    operation = native(training, fused)
    state = _checkpoint.get()
    if state is None:
        return operation
    return partial(_apply_bda, layer, operation, state, training)


@torch.compiler.disable
def _apply_bda(layer, operation, state, training, projected_with_bias, residual, prob):
    projected, bias = projected_with_bias
    if (state.layer is not layer or state.residual_sum is not None or projected is not state.projected
            or projected._version != state.projected_version or not training or prob != 0 or bias is not None
            or projected.dtype != torch.bfloat16 or residual.dtype != projected.dtype
            or residual.shape != projected.shape):
        raise RuntimeError("Expected a direct, zero-dropout BF16 mixer residual with no bias")
    state.projected = None
    if state.replay:
        if not _same_storage(projected, state.saved) or state.saved._version != state.version:
            raise RuntimeError("Terminal value changed between the projection and its residual")
        result = _ResidualGradient.apply(projected, residual)
    else:
        result = operation(projected_with_bias, residual, prob)
    state.residual_sum = result
    state.residual_version = result._version
    return result


def configure_terminal_replay(models):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.bridge.models.qwen.qwen35.modeling.hybrid import Qwen35HybridAttentionLayer
    from megatron.bridge.models.qwen.qwen35.modeling.hybrid_model import Qwen35VLHybridAttentionLayer
    from megatron.core.extensions.transformer_engine import TERowParallelLinear
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.transformer.identity_op import IdentityOp

    model, = models
    layers = model.language_model.decoder.layers
    if len(layers) not in (64, 128):
        raise ValueError(f"Expected 64 or 128 dense hybrid decoder positions, found {len(layers)}")
    for pos in range(0, len(layers), 2):
        layer = layers[pos]
        if pos % 8 == 6:
            layer_cls, mixer_cls, attr = Qwen35VLHybridAttentionLayer, Qwen3VLSelfAttention, "linear_proj"
        else:
            layer_cls, mixer_cls, attr = Qwen35HybridAttentionLayer, GatedDeltaNet, "out_proj"
        if type(layer) is not layer_cls or type(layer.self_attention) is not mixer_cls:
            raise ValueError(f"Unexpected native mixer at decoder position {pos}")
        cfg, mixer = layer.config, layer.self_attention
        proj = getattr(mixer, attr)
        out_dim = (cfg.num_attention_heads * cfg.kv_channels if attr == "linear_proj"
                   else mixer.num_value_heads * mixer.value_head_dim)
        if (type(proj) is not TERowParallelLinear
                or proj.weight.shape != (cfg.hidden_size, out_dim) or proj.use_bias
                or proj.tp_size != 1 or layer.hidden_dropout != 0 or cfg.fp32_residual_connection
                or cfg.context_parallel_size != 1 or cfg.fine_grained_activation_offloading or cfg.cpu_offloading
                or cfg.residual_stream_recompute_num_layers is not None or cfg.cuda_graph_impl != "none"
                or layer._get_residual_connection_for_self_attention(operation="write") is not None
                or layer.recompute_input_layernorm or bool(getattr(mixer, "recompute_norm_out", False))
                or layer.self_attn_bda is not get_bias_dropout_add
                or type(layer.cross_attention) is not IdentityOp or type(layer.mlp) is not IdentityOp):
            raise ValueError(f"Unsupported terminal projection/residual at decoder position {pos}")
        proj.forward = partial(_project, layer, proj, proj.forward)
        layer.self_attn_bda = partial(_bda, layer, layer.self_attn_bda)
    return models


@contextmanager
def terminal_checkpoint_replay():
    from megatron.core.activation_policy.recompute import recompute
    from transformer_engine.pytorch.module import linear

    with (patch.object(recompute, "precision_aware_checkpoint", partial(_scoped_checkpoint, recompute.precision_aware_checkpoint)),
          patch.object(linear, "general_gemm", partial(_gemm, linear.general_gemm))):
        yield
