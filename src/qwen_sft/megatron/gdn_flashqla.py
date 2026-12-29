"""Run the Qwen3.5 Action58 packed recurrence with compact BF16 FlashQLA heads."""

from functools import partial

import torch
from torch import nn

from .gdn_gva import _prepare_grouped_inputs


class FlashQLAGatedDeltaNetAttention(nn.Module):
    """Adapt the native GDN core interface to the packed FlashQLA training path."""

    def __init__(self, *, reuse_replayed_state=False):
        super().__init__()
        self.reuse_replayed_state = reuse_replayed_state

    @torch.compiler.disable
    def forward(
        self, q, k, v, g, beta, initial_state=None, output_final_state=False,
        use_qk_l2norm_in_kernel=False, cu_seqlens=None,
    ):
        if (
            initial_state is not None or output_final_state or use_qk_l2norm_in_kernel
            or cu_seqlens is None or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2
            or cu_seqlens.dtype != torch.int32 or cu_seqlens.device != q.device
        ):
            raise ValueError("FlashQLA GDN requires native packed offsets and externally normalized Q/K")
        if (
            not q.is_cuda or q.ndim != 4 or q.size(0) != 1 or q.shape[2:] != (16, 128)
            or k.shape != q.shape or v.shape != (*q.shape[:2], 32, 128)
            or g.shape != v.shape[:3] or beta.shape != g.shape
            or not all(t.dtype == torch.bfloat16 for t in (q, k, v))
            or not all(t.device == q.device for t in (k, v, g, beta))
        ):
            raise ValueError("FlashQLA GDN requires packed BF16 Qwen3.5 inputs with 16 Q/K and 32 value heads")

        if self.reuse_replayed_state and self.training and torch.is_grad_enabled():
            from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing

            if is_activation_recomputing():
                from .gdn_flashqla_replay import replay_flashqla_chunk

                return replay_flashqla_chunk(q, k, v, g.float(), beta.float(), cu_seqlens), None

        from flash_qla import chunk_gated_delta_rule

        # Checkpoint forward can run under no_grad. Keep the kernel's training
        # policy connected to the module mode for both forward and replay.
        return chunk_gated_delta_rule(
            q, k, v, g.float(), beta.float(), cu_seqlens=cu_seqlens, auto_cp=False, is_train=self.training,
        )


def enable_gdn_flashqla(models, *, strided_gate=False, reuse_replayed_state=False):
    """Install FlashQLA after the native GDN projection and replay hooks."""
    from megatron.core.extensions.transformer_engine import TEGatedDeltaNetAttention
    from megatron.core.jit import jit_fuser
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.core.ssm.gated_delta_net.common import l2norm

    model, = models
    if reuse_replayed_state and torch.cuda.get_device_capability() != (9, 0):
        raise ValueError("FlashQLA replay state requires the pinned SM90 layout")
    mixers = [module for module in model.language_model.modules() if type(module) is GatedDeltaNet]
    if len(mixers) != 24:
        raise ValueError(f"Expected the 24 Qwen3.5-9B GatedDeltaNet layers, found {len(mixers)}")
    prepare = jit_fuser(_prepare_grouped_inputs)
    for mixer in mixers:
        native = getattr(mixer, "core_attention", None)
        if (
            mixer.gdn_backend != "transformer_engine" or type(native) is not TEGatedDeltaNetAttention
            or native is not mixer.gated_delta_rule or tuple(native.parameters()) or tuple(native.buffers())
            or mixer.gdn_pre_gated_delta_rule_fusion or not mixer.use_qk_l2norm
            or mixer.config.deterministic_mode or mixer.config.cuda_graph_impl != "none"
            or (mixer.tp_size, mixer.cp_size, mixer.sp_size) != (1, 1, 1)
            or (mixer.num_key_heads, mixer.num_value_heads, mixer.key_head_dim, mixer.value_head_dim)
            != (16, 32, 128, 128)
        ):
            raise ValueError("FlashQLA requires the stateless, normalized, unfused Qwen3.5-9B TE GDN core")
        if strided_gate and (
            not mixer.config.gdn_gated_output_norm_fusion or mixer.activation not in ("silu", "swish")
        ):
            raise ValueError("FlashQLA strided gate requires native fused RMSNorm and SiLU")
        core = FlashQLAGatedDeltaNetAttention(reuse_replayed_state=reuse_replayed_state).train(mixer.training)
        mixer.core_attention = mixer.gated_delta_rule = core
        mixer._prepare_input_for_gated_delta_rule = partial(prepare, mixer, l2norm, strided_gate=strided_gate)
    return models
