"""Release the input saved by a retained Qwen3.5 FFN down projection."""

from functools import partial

import torch
import torch.nn.functional as F


@torch.compiler.disable
def _retained_swiglu_forward(mlp, hidden_states, per_token_scale=None, **kwargs):
    from megatron.core.activation_policy.recompute.checkpointing import CheckpointWithoutOutput
    from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl

    if per_token_scale is not None:
        raise ValueError("Retained Qwen3.5 SwiGLU expects the ordinary dense FFN")
    projected, bias = mlp.linear_fc1(hidden_states)
    if bias is not None or projected.dtype != torch.bfloat16:
        raise ValueError("Retained Qwen3.5 SwiGLU expects a bias-free BF16 FC1")
    # Pass None explicitly: in this Core revision the default False still
    # requests the TE FP8 recompute context. Both GEMMs retain native autograd.
    checkpoint = CheckpointWithoutOutput(fp8=None)
    gated = checkpoint.checkpoint(bias_swiglu_impl, projected, None)
    output, output_bias = mlp.linear_fc2(gated)
    # TE BF16 TP1 saves its contiguous input (or a view) for wgrad. The native
    # checkpoint releases that shared storage and rebuilds it before FC2 backward.
    checkpoint.discard_output_and_register_recompute(output)
    return output, output_bias


def configure_retained_swiglu(layers):
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear, TERowParallelLinear
    from megatron.core.transformer.mlp import MLP

    for layer in layers:
        mlp = layer.mlp
        cfg = mlp.config
        if (type(mlp) is not MLP or not isinstance(mlp.linear_fc1, TELayerNormColumnParallelLinear)
                or not isinstance(mlp.linear_fc2, TERowParallelLinear) or cfg.add_bias_linear
                or cfg.use_te_activation_func or not cfg.bias_activation_fusion or not cfg.gated_linear_unit
                or mlp.activation_func is not F.silu or cfg.activation_func_fp8_input_store
                or cfg.activation_func_clamp_value is not None or cfg.activation_func_tanh_clamp_scale is not None
                or cfg.activation_func_tanh_clamp_scale_linear is not None or cfg.cpu_offloading
                or cfg.tensor_model_parallel_size != 1):
            raise ValueError("Retained SwiGLU requires the pinned bias-free Qwen3.5 BF16 TE MLP")
        mlp.forward = partial(_retained_swiglu_forward, mlp)
