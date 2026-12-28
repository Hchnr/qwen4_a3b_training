"""Retain the native BF16 QKV and output projections of selected packed attention layers."""

from functools import partial

import torch


class _PassedProjection(torch.nn.Module):
    def forward(self, projected):
        return projected, None


class _ProjectedAttention:
    # Megatron's apply_module requires a genuine nn.Module. The identity has
    # no hooks, parameters or buffers and never joins the model's module tree.
    linear_qkv = linear_proj = _PassedProjection()

    def __init__(self, attention):
        self.attention = attention

    def __getattr__(self, name):
        return getattr(self.attention, name)

    def get_query_key_value_tensors(self, projected, key_value_states, *, output_gate):
        from megatron.core.transformer.attention import SelfAttention

        return SelfAttention.get_query_key_value_tensors(
            self, projected, key_value_states, output_gate=output_gate
        )


def _gated_attention(projected, attention, mask, rope, packed):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention

    # Keep the actual Bridge Q/K normalization, Qwen absolute rotary embedding,
    # THD masks/offsets, native attention and output gate on both passes. Resolve
    # the modules on the live attention so FSDP can change its parameter views.
    gated, _ = Qwen3VLSelfAttention.forward(
        _ProjectedAttention(attention), projected, mask, rotary_pos_emb=rope, packed_seq_params=packed
    )
    return gated


@torch.compiler.disable
def _forward(
    attention, hidden_states, attention_mask, key_value_states=None, inference_context=None, rotary_pos_emb=None,
    rotary_pos_cos=None, rotary_pos_sin=None, attention_bias=None, packed_seq_params=None, sequence_len_offset=None,
    *, inference_params=None, rotary_pos_cos_sin=None,
):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.core.activation_policy.recompute.checkpointing import CheckpointWithoutOutput

    rotations = rotary_pos_emb if isinstance(rotary_pos_emb, tuple) else (rotary_pos_emb,)
    if (
        not attention.training or not torch.is_grad_enabled() or packed_seq_params is None
        or packed_seq_params.qkv_format != "thd" or not hidden_states.requires_grad
        or any(x is not None for x in (key_value_states, inference_context, rotary_pos_cos, rotary_pos_sin,
                                       attention_bias, sequence_len_offset, inference_params, rotary_pos_cos_sin))
        or (attention_mask is not None and attention_mask.requires_grad)
        or any(t is not None and t.requires_grad for t in rotations)
    ):
        return Qwen3VLSelfAttention.forward(
            attention, hidden_states, attention_mask, key_value_states, inference_context, rotary_pos_emb,
            rotary_pos_cos, rotary_pos_sin, attention_bias, packed_seq_params, sequence_len_offset,
            inference_params=inference_params, rotary_pos_cos_sin=rotary_pos_cos_sin,
        )

    projected, bias = attention.linear_qkv(hidden_states)
    if (bias is not None or projected.dtype != torch.bfloat16 or hidden_states.ndim != 3
            or hidden_states.shape[1] != 1 or projected.shape[:2] != hidden_states.shape[:2]):
        raise RuntimeError("Expected native bias-free packed BF16 QKV projection")
    checkpoint = CheckpointWithoutOutput(fp8=None)
    gated = checkpoint.checkpoint(_gated_attention, projected, attention, attention_mask, rotary_pos_emb, packed_seq_params)
    if (gated.shape != hidden_states.shape or gated.dtype != projected.dtype or not gated.is_contiguous()
            or torch._C._is_alias_of(gated, projected)):
        raise RuntimeError("Expected separate contiguous BF16 gated output before the native output projection")
    output, bias = attention.linear_proj(gated)
    checkpoint.discard_output_and_register_recompute(output)
    return output, bias


def configure_attention_core_recompute(models, *, positions, recompute_input_norm=False):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear, TERowParallelLinear

    from .ffn_norm_replay import configure_projection_norm_replay
    from .gdn_core_recompute import _atomic_mixer

    (model,) = models
    layers = model.language_model.decoder.layers
    if len(layers) not in (64, 128):
        raise ValueError(f"Expected the complete native dense Qwen decoder, found {len(layers)} positions")
    for pos in positions:
        if pos not in range(6, len(layers), 8):
            raise ValueError(f"Expected a gated full-attention decoder position, got {pos}")
        attention = layers[pos].self_attention
        cfg = attention.config
        if (
            type(attention) is not Qwen3VLSelfAttention
            or not cfg.attention_output_gate or not cfg.qk_layernorm
            or (cfg.tensor_model_parallel_size, cfg.context_parallel_size, cfg.pipeline_model_parallel_size) != (1, 1, 1)
            or cfg.sequence_parallel or cfg.cpu_offloading or cfg.fine_grained_activation_offloading
            or cfg.cuda_graph_impl != "none" or cfg.attention_dropout != 0 or attention.checkpoint_core_attention
            or cfg.params_dtype != torch.bfloat16
            or type(attention.linear_qkv) is not TELayerNormColumnParallelLinear
            or type(attention.linear_proj) is not TERowParallelLinear
            or attention.linear_qkv.use_bias or attention.linear_proj.use_bias
            or attention.linear_qkv.normalization != "RMSNorm"
            or attention.linear_qkv.weight.shape != (
                2 * cfg.num_attention_heads * cfg.kv_channels + 2 * cfg.num_query_groups * cfg.kv_channels,
                cfg.hidden_size)
            or attention.linear_proj.weight.shape != (cfg.hidden_size,
                                                      cfg.num_attention_heads * cfg.kv_channels)
            or attention.q_layernorm is None or attention.k_layernorm is None
        ):
            raise ValueError(f"Expected bias-free native BF16 TP1 packed gated dense Qwen attention at position {pos}")
        if recompute_input_norm:
            configure_projection_norm_replay(attention.linear_qkv)
        attention.forward = partial(_forward, attention)
        attention.supports_two_stage_attention = _atomic_mixer
    return models
