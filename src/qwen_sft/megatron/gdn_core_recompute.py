"""Checkpoint the packed GDN core between its two native BF16 projections."""

from functools import partial
import os

import torch


class _ProjectedCore:
    """Call-local receiver for Core's native method; the argument is already QKVZBA."""

    def __init__(self, mixer):
        self.mixer = mixer

    def __getattr__(self, name):
        # Resolve parameters and actual bound methods afresh on both passes so
        # the replay sees FSDP's current unsharded parameter views.
        return getattr(self.mixer, name)

    @staticmethod
    def in_proj(projected):
        return projected, None


def _core(projected, mixer, packed):
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

    # At CP=SP=1 the native method reads only the sequence/batch axes and device
    # of its first argument before calling in_proj. The adapters for packed
    # offsets, convolution, the native recurrence and gated norm live on the real mixer.
    if os.environ.get("QWEN35_EXPERIMENT_FLASHQLA_REPLAY_H") != "1":
        return GatedDeltaNet.forward_pre_attn_and_core_attn(
            _ProjectedCore(mixer), projected, attention_mask=None, packed_seq_params=packed
        )
    from .gdn_flashqla_replay_h import replay_core_scope

    with replay_core_scope():
        return GatedDeltaNet.forward_pre_attn_and_core_attn(
            _ProjectedCore(mixer), projected, attention_mask=None, packed_seq_params=packed
        )


@torch.compiler.disable
def _forward(
    mixer,
    hidden_states,
    attention_mask,
    inference_context=None,
    packed_seq_params=None,
    sequence_len_offset=None,
    *,
    inference_params=None,
    **kwargs,
):
    from megatron.core.activation_policy.recompute.checkpointing import CheckpointWithoutOutput
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

    if (
        not mixer.training
        or not torch.is_grad_enabled()
        or inference_context is not None
        or inference_params is not None
        or packed_seq_params is None
        or packed_seq_params.qkv_format != "thd"
        or kwargs.get("packed_sequence_cp_metadata") is not None
    ):
        return GatedDeltaNet.forward(
            mixer,
            hidden_states,
            attention_mask,
            inference_context,
            packed_seq_params,
            sequence_len_offset,
            inference_params=inference_params,
            **kwargs,
        )
    projected, bias = mixer.in_proj(hidden_states)
    if (
        bias is not None
        or projected.dtype != torch.bfloat16
        or hidden_states.ndim != 3
        or hidden_states.shape[1] != 1
        or projected.shape != (*hidden_states.shape[:2], mixer.in_proj_dim)
    ):
        raise RuntimeError("Expected native packed BF16 GDN input projection with no bias")
    checkpoint = CheckpointWithoutOutput(fp8=None)
    norm_out = checkpoint.checkpoint(_core, projected, mixer, packed_seq_params)
    if (
        norm_out.dtype != projected.dtype
        or norm_out.shape != hidden_states.shape
        or not norm_out.is_contiguous()
        or torch._C._is_alias_of(norm_out, projected)
    ):
        raise RuntimeError("Expected a separate contiguous BF16 norm output for native GDN out_proj")
    output, bias = mixer.forward_post_core_attn(norm_out)
    # Native TE TP1 saves this norm_out directly for wgrad. Rebuild its exact
    # storage before projection backward; both GEMMs retain their native autograd.
    checkpoint.discard_output_and_register_recompute(output)
    return output, bias


def _atomic_mixer():
    # Match the native GDN's scheduling contract for its own selective checkpoints.
    return False


def configure_gdn_core_recompute(models, *, positions, recompute_input_norm=False):
    from megatron.core.extensions.transformer_engine import (
        TEGatedDeltaNetAttention,
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from .ffn_norm_replay import configure_projection_norm_replay

    (model,) = models
    layers = model.language_model.decoder.layers
    if len(layers) != 64:
        raise ValueError("Expected the complete native Qwen3.5-9B decoder")
    for pos in positions:
        if pos not in range(0, 64, 2) or pos % 8 == 6:
            raise ValueError(f"Expected a native GDN decoder position, got {pos}")
        mixer = layers[pos].self_attention
        if (
            type(mixer) is not GatedDeltaNet
            or mixer.gdn_backend not in ("fla", "transformer_engine")
            or (mixer.gdn_backend == "transformer_engine" and (
                type(mixer.gated_delta_rule) is not TEGatedDeltaNetAttention
                or mixer.gated_delta_rule is not mixer.core_attention
                or (mixer.num_key_heads, mixer.num_value_heads, mixer.key_head_dim, mixer.value_head_dim)
                != (16, 32, 128, 128)
            ))
            or mixer.gdn_pre_gated_delta_rule_fusion
            or not mixer.use_qk_l2norm
            or (mixer.tp_size, mixer.cp_size, mixer.sp_size) != (1, 1, 1)
            or mixer.recompute_norm_out
            or mixer.recompute_gdn
            or mixer.config.cpu_offloading
            or mixer.config.fine_grained_activation_offloading
            or mixer.config.cuda_graph_impl != "none"
            or type(mixer.in_proj) is not TELayerNormColumnParallelLinear
            or type(mixer.out_proj) is not TERowParallelLinear
            or mixer.in_proj.use_bias
            or mixer.out_proj.use_bias
            or mixer.in_proj.normalization != "RMSNorm"
            or mixer.in_proj.weight.shape != (12352, 4096)
            or mixer.out_proj.weight.shape != (4096, 4096)
        ):
            raise ValueError(f"Expected a native BF16 TP1 packed Qwen3.5 GDN at decoder position {pos}")
        if recompute_input_norm:
            configure_projection_norm_replay(mixer.in_proj)
        mixer.forward = partial(_forward, mixer)
        mixer.supports_two_stage_attention = _atomic_mixer
    return models
