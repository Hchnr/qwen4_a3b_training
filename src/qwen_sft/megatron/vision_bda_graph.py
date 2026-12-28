"""Experimental CUDA Graph isolation for zero-dropout Qwen3.5 vision BDA.

The captured function has one fresh output, reads but never mutates inputs,
and must retain no autograd-saved tensors. This remains disabled until its
native multi-microbatch CUDA correctness gate and FSDP test pass.
"""

import torch


def _pointwise_residual_add(x, residual):
    # This graph deliberately has no bias input. Its backward cannot produce
    # the broadcast-reduced bias gradient that must survive GA microbatches.
    return residual + x


def _storage_range(tensor):
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return tensor.device, storage._cdata, start, start + storage.nbytes()


def _aliases(left, right):
    if torch._C._is_alias_of(left, right):
        return True
    ldev, lid, lbegin, lend = _storage_range(left)
    rdev, rid, rbegin, rend = _storage_range(right)
    return ldev == rdev and (lid == rid or (lbegin < rend and rbegin < lend))


class VisionBDACapture:
    """One native-style BDA factory, with output cloned outside compilation."""

    def __init__(self, *, compiler=torch.compile):
        self._compiled = compiler(
            _pointwise_residual_add, backend="inductor", fullgraph=True, dynamic=False,
            options={"triton.cudagraphs": True, "triton.cudagraph_unexpected_rerecord_limit": 2,
                     "emulate_precision_casts": True},
        )
        # The enclosing vision layer also uses Dynamo. This must be an eager
        # graph break so cloning runs after, never inside, the BDA CUDA graph.
        self._eager_apply = torch.compiler.disable(self._apply)

    @torch.compiler.disable
    def __call__(self, training, fused):
        if training is not True or fused is not False:
            # Native JIT-fused bias/add can differ in BF16 intermediate
            # rounding. Do not silently substitute the unfused semantics.
            raise ValueError("vision BDA graph requires unfused native training")
        return self._eager_apply

    def _apply(self, x_with_bias, residual, prob):
        if type(x_with_bias) is not tuple or len(x_with_bias) != 2:
            raise ValueError("vision BDA graph requires the native (activation, bias) tuple")
        x, bias = x_with_bias
        if type(prob) not in (float, int) or prob != 0:
            raise ValueError("vision BDA graph requires zero dropout")
        if type(x) is not torch.Tensor or type(residual) is not torch.Tensor:
            raise ValueError("vision BDA graph requires ordinary activation tensors")
        if bias is not None and type(bias) not in (torch.Tensor, torch.nn.Parameter):
            raise ValueError("vision BDA graph requires an ordinary bias tensor")
        operands = (x, residual) if bias is None else (x, residual, bias)
        if any(value.layout != torch.strided or value.device != x.device for value in operands):
            raise ValueError("vision BDA graph requires same-device strided inputs")
        if x.dtype != torch.bfloat16 or residual.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("vision BDA graph requires BF16 activations and BF16/FP32 residual")
        if x.ndim == 0:
            raise ValueError("vision BDA graph requires a hidden dimension")
        if bias is not None and (bias.dtype != x.dtype or bias.shape != (x.shape[-1],)):
            raise ValueError("vision BDA graph requires a BF16 hidden-size bias")
        if x.shape != residual.shape:
            raise ValueError("vision BDA graph requires equal activation and residual shapes")
        # Preserve native unfused BDA's casts and operation order, including
        # BF16 rounding of x+bias. Keep this operation eager: capturing bias
        # made its accumulated gradient a graph-owned output, which was
        # invalidated across GA microbatches on the pinned PyTorch build.
        prepared_x = x
        prepared_bias = bias
        if x.dtype != residual.dtype:
            prepared_x = x.to(residual.dtype)
            if bias is not None:
                prepared_bias = bias.to(residual.dtype)
        if prepared_bias is not None:
            prepared_x = prepared_x + prepared_bias
        output = self._compiled(prepared_x, residual)
        if type(output) is not torch.Tensor or output.shape != residual.shape or output.dtype != residual.dtype:
            raise RuntimeError("vision BDA graph returned an unexpected output")
        if any(_aliases(output, value) for value in (*operands, prepared_x)):
            raise RuntimeError("vision BDA graph output aliases an input")
        if output.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("vision BDA output cannot be isolated during CUDA capture")
        return output.clone()


def configure_vision_bda_graph(model, *, compiler=torch.compile):
    """Replace only the native visual decoder's two BDA factories."""
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

    vision = getattr(model, "vision_model", None)
    if vision is None or not getattr(vision.decoder, "layers", None):
        raise ValueError("vision BDA graph requires native vision decoder layers")
    layers = tuple(vision.decoder.layers)
    for layer in layers:
        if layer.self_attn_bda is not get_bias_dropout_add or layer.mlp_bda is not get_bias_dropout_add:
            raise ValueError("vision BDA graph requires the unmodified native BDA factory")
        if layer.hidden_dropout != 0:
            raise ValueError("vision BDA graph requires zero hidden dropout")
        if layer.config.bias_dropout_fusion is not False:
            raise ValueError("vision BDA graph requires unfused native BDA")
    capture = VisionBDACapture(compiler=compiler)
    for layer in layers:
        layer.self_attn_bda = capture
        layer.mlp_bda = capture
    return model
