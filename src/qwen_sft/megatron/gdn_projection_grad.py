"""Write packed GDN convolution gradients directly into the projection gradient."""

from functools import partial

import torch
from torch.autograd.function import once_differentiable


_PROJECTION_SPLIT = (8192, 4096, 32, 32)


class _ProjectedCausalConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, weight, seq_idx, conv_forward, conv_backward):
        qkv, gate, beta, alpha = projected.split(_PROJECTION_SPLIT, dim=-1)
        x = qkv.transpose(1, 2)
        y = conv_forward(x, weight, None, seq_idx, None, None, True)
        ctx.save_for_backward(x, weight, seq_idx)
        ctx.conv_backward = conv_backward
        return y.transpose(1, 2), gate, beta, alpha

    @staticmethod
    @once_differentiable
    def backward(ctx, dqkv, dgate, dbeta, dalpha):
        x, weight, seq_idx = ctx.saved_tensors
        dout = dqkv.transpose(1, 2)
        if dout.stride(2) != 1 and dout.stride(1) != 1:
            dout = dout.contiguous()

        dprojected = x.new_empty((x.size(0), x.size(2), sum(_PROJECTION_SPLIT)))
        dx = dprojected[..., :_PROJECTION_SPLIT[0]].transpose(1, 2)
        # Both the activation and its destination are channel-last and have
        # eight-element-aligned token strides, as in Megatron's fused pre-GDN.
        actual_dx, dweight, _, _ = ctx.conv_backward(x, weight, None, dout, seq_idx, None, None, dx, False, True)
        if actual_dx is not dx:
            raise RuntimeError("Expected causal convolution to write into the supplied gradient view")
        torch.cat((dgate, dbeta, dalpha), dim=-1, out=dprojected[..., _PROJECTION_SPLIT[0]:])
        return dprojected, dweight, None, None, None


@torch.compiler.disable
def _prepare_with_direct_grad(mixer, native, conv_forward, conv_backward,
                              projected, batch, seq_len, cp_size, cp_group, cu_seqlens_q=None, cp_context=None):
    from .gdn_conv import _sequence_ids
    from .packing import action58_cpu_offsets

    metadata = action58_cpu_offsets(cu_seqlens_q)
    weight = mixer.conv1d.weight
    # Leave non-Action58 calls and inputs outside the pinned training layout on
    # Megatron's standard pre-GDN path.
    if (not mixer.training or metadata is None or metadata.total_tokens != seq_len
            or cp_context is not None or cp_size != 1 or (cp_group is not None and cp_group.size() != 1)
            or batch != 1 or not projected.is_cuda or projected.dtype != torch.bfloat16
            or projected.shape != (seq_len, 1, sum(_PROJECTION_SPLIT)) or not projected.is_contiguous()
            or projected.stride(0) % 8 or projected.stride(1) % 8 or projected.storage_offset() % 8
            or weight.shape != (8192, 1, 4)
            or weight.dtype != projected.dtype or weight.device != projected.device):
        return native(projected, batch, seq_len, cp_size, cp_group, cu_seqlens_q, cp_context)

    qkv, gate, beta, alpha = _ProjectedCausalConv.apply(
        projected.transpose(0, 1), weight.squeeze(1), _sequence_ids(cu_seqlens_q, metadata),
        conv_forward, conv_backward,
    )
    inputs = mixer._prepare_input_for_gated_delta_rule(
        qkv, gate.reshape(batch, seq_len, 32, 128), mixer.A_log, mixer.dt_bias,
        batch, seq_len, beta, alpha, cp_size_headwise=cp_size,
    )
    return inputs["q"], inputs["k"], inputs["v"], inputs["gate"], inputs["beta"], inputs["g"]


def install_direct_gdn_projection_grad(mixer):
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function, causal_conv1d_fwd_function

    if (mixer.conv_bias or mixer.config.deterministic_mode or mixer.activation not in ("silu", "swish")
            or (mixer.num_key_heads, mixer.num_value_heads, mixer.key_head_dim, mixer.value_head_dim)
            != (16, 32, 128, 128)):
        raise ValueError("Expected the native bias-free Qwen3.5 packed BF16 convolution")
    mixer.pre_gated_delta_rule = partial(
        _prepare_with_direct_grad, mixer, mixer.pre_gated_delta_rule,
        causal_conv1d_fwd_function, causal_conv1d_bwd_function,
    )
