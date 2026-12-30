"""Standalone Qwen4-Exp MTP decoder assembly.

This module does not attach itself to a model or enable training. The supplied
next embedding must already be shifted inside each packed document, including
any merged vision feature. An explicit opt-in installs the project QSA layer
and returns its KL separately from the mixed hidden states.
"""

from copy import deepcopy

import torch
from torch import nn

from .mtp import MTPInputFusion


class MTPDecoder(nn.Module):
    """A single complete QSA/MoE layer and its independent output mixer."""

    def __init__(self, layer: nn.Module, mixer: nn.Module, *, qsa_auxiliary=False):
        super().__init__()
        self.layers = nn.ModuleList([layer])
        self.final_norm = mixer
        self.qsa_auxiliary = qsa_auxiliary
        # Only the transformer layer is replayed. The fusion and final mixer
        # remain outside the checkpoint so their FSDP owner is not bypassed.
        self.flash_checkpoint_fn = None

    def forward(self, hidden_states: torch.Tensor, *, attention_mask=None, rotary_pos_emb=None,
                packed_seq_params=None, segment_lengths=None, valid_lengths=None, query_chunk=64):
        # This follows the pinned HybridStack convention, where a transformer
        # layer returns (hidden_states, context). Context is unused for this
        # decoder-only configuration.
        if self.qsa_auxiliary:
            if segment_lengths is None:
                raise ValueError("MTP QSA auxiliary loss requires document boundaries")
            def run_layer(hidden):
                return self.layers[0](hidden, attention_mask=attention_mask,
                                      rotary_pos_emb=rotary_pos_emb, packed_seq_params=packed_seq_params,
                                      segment_lengths=segment_lengths, valid_lengths=valid_lengths,
                                      mtp=True, query_chunk=query_chunk)
            result = (self.flash_checkpoint_fn(run_layer, hidden_states)
                      if self.training and self.flash_checkpoint_fn is not None
                      else run_layer(hidden_states))
            if (not isinstance(result, tuple) or len(result) != 2
                    or not isinstance(result[1], torch.Tensor) or result[1].ndim != 0):
                raise RuntimeError("MTP QSA layer must return hidden states and a scalar KL")
            return self.final_norm(result[0]), result[1]
        if segment_lengths is not None or valid_lengths is not None:
            raise ValueError("document boundaries require the MTP QSA auxiliary path")
        result = self.layers[0](hidden_states, attention_mask=attention_mask,
                                rotary_pos_emb=rotary_pos_emb, packed_seq_params=packed_seq_params)
        if not isinstance(result, tuple) or len(result) != 2 or result[1] is not None:
            raise RuntimeError("MTP layer must return decoder hidden states and no cross-attention context")
        return self.final_norm(result[0])


class MTPAdapter(nn.Module):
    """Fuse four trunk streams with a next-token embedding, then decode them.

    The caller handles label/mask shifting and invokes the shared language
    output head. This adapter owns no word embedding or output head.
    """

    def __init__(self, fusion: MTPInputFusion, decoder: MTPDecoder):
        super().__init__()
        self.fusion = fusion
        self.decoder = decoder

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        """Preserve the MTP layer's expert sharding in torch_dist checkpoints.

        The generic helper flattens an ordinary ``nn.Module`` subtree and
        would incorrectly mark MTP expert shards as replicated. Descend past
        our plain adapter/decoder/ModuleList wrappers and delegate the actual
        layer to its native Megatron checkpoint implementation instead.
        """
        from megatron.core import parallel_state
        from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group, sharded_state_dict_default

        if (set(self._modules) != {'fusion', 'decoder'}
                or set(self.decoder._modules) != {'layers', 'final_norm'}
                or len(self.decoder.layers) != 1):
            raise RuntimeError('MTP checkpoint layout differs from the validated single-layer adapter')
        for module in (self, self.decoder, self.decoder.layers):
            if (any(value is not None for value in module._parameters.values())
                    or any(value is not None and name not in module._non_persistent_buffers_set
                           for name, value in module._buffers.items())):
                raise RuntimeError('MTP wrapper has unexpected direct checkpoint tensors')
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        layer = self.decoder.layers[0]
        collection = getattr(layer, 'pg_collection', None)
        tp_group = getattr(collection, 'tp', None) if collection is not None else None
        if tp_group is None:
            tp_group = parallel_state.get_tensor_model_parallel_group()
        result = {}
        for module, suffix in ((self.fusion, 'fusion.'),
                               (layer, 'decoder.layers.0.'),
                               (self.decoder.final_norm, 'decoder.final_norm.')):
            part = sharded_state_dict_default(module, prefix + suffix, sharded_offsets, metadata,
                                              tp_group=tp_group)
            if result.keys() & part.keys():
                raise RuntimeError('MTP checkpoint produced duplicate state keys')
            result.update(part)
        return result

    def forward(self, trunk_hidden: torch.Tensor, next_embedding: torch.Tensor, *,
                attention_mask=None, rotary_pos_emb=None, packed_seq_params=None,
                segment_lengths=None, valid_lengths=None, query_chunk=64):
        kwargs = dict(attention_mask=attention_mask, rotary_pos_emb=rotary_pos_emb,
                      packed_seq_params=packed_seq_params)
        if self.decoder.qsa_auxiliary:
            kwargs.update(segment_lengths=segment_lengths, valid_lengths=valid_lengths, query_chunk=query_chunk)
        elif segment_lengths is not None or valid_lengths is not None:
            raise ValueError("document boundaries require the MTP QSA auxiliary path")
        return self.decoder(self.fusion(trunk_hidden, next_embedding), **kwargs)


def _qsa_layer_submodules(config):
    """Select one pinned QSA block without the main decoder's PLE module."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.layer_specs import get_qwen4_exp_block_spec
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QwenSparseSelfAttention
    from megatron.core.transformer.identity_op import IdentityOp

    spec = get_qwen4_exp_block_spec(config)
    for layer in spec.layer_specs:
        submodules = layer.submodules
        attention = getattr(submodules.self_attention, 'module', None)
        if attention is QwenSparseSelfAttention and submodules.per_layer_embedding is IdentityOp:
            return deepcopy(submodules)
    raise ValueError("No QSA decoder block without PLE exists in the pinned layer specs")


def build_mtp_adapter(config, *, pg_collection, device, name='mtp', qsa_auxiliary=False):
    """Build the project MTP module using the pinned Qwen4-Exp layer spec.

    The project model must attach this object as ``mtp`` before parameter
    wrapping and use the mapping factory in ``bridge.py``. With
    ``qsa_auxiliary=True``, construct the project QSA layer and unfreeze its
    indexer before wrapping. This function does not attach the module to the
    trunk or wire its loss into a training objective. The explicit device applies
    to the decoder, mixer, and fusion.
    """
    from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import GatedResidualOutputMixer
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpTransformerLayer

    if pg_collection is None:
        raise ValueError("MTP construction requires explicit process groups")
    if (config.pipeline_model_parallel_size != 1 or config.context_parallel_size != 1
            or config.tensor_model_parallel_size != 1 or config.expert_tensor_parallel_size != 1):
        raise ValueError("MTP adapter requires TP=PP=CP=ETP=1")
    if (not config.num_moe_experts or not config.qsa_indexer_n_heads
            or config.mhc_num_residual_streams != 4 or config.mhc_variant != 'gated_residual'
            or config.enable_mhc_connections or config.mtp_num_layers is not None):
        raise ValueError("MTP adapter requires QSA, MoE and four gated-residual streams")
    if config.moe_router_load_balancing_type != 'none' or config.moe_aux_loss_coeff != 0:
        raise ValueError("MTP adapter requires auxiliary router losses disabled")
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    elif device.type in ('cpu', 'meta'):
        device = torch.device(device.type)
    submodules = _qsa_layer_submodules(config)
    layer_cls = Qwen4ExpTransformerLayer
    if qsa_auxiliary:
        from .qsa_attention import FlashNextQSAAttention
        from .qsa_layer import FlashNextQSAMTPLayer

        submodules.self_attention.module = FlashNextQSAAttention
        layer_cls = FlashNextQSAMTPLayer
    # The pinned hyper-connection constructor does not accept is_mtp_layer.
    # Keep a local one-based layer number and distinguish its router by the
    # stable module name, not by the trunk layer number. Global router metrics
    # and the project MTP loss must be installed separately.
    with torch.device(device):
        layer = layer_cls(config=config, submodules=submodules, layer_number=1,
                          pg_collection=pg_collection, name=f'{name}.decoder.layers.0')
        if qsa_auxiliary:
            layer.self_attention.indexer.requires_grad_(True)
        mixer = GatedResidualOutputMixer(config)
        fusion = MTPInputFusion(config.hidden_size, hc_count=config.mhc_num_residual_streams,
                                eps=config.layernorm_epsilon, dtype=config.params_dtype)
    adapter = MTPAdapter(fusion, MTPDecoder(layer, mixer, qsa_auxiliary=qsa_auxiliary))
    misplaced = [(key, str(tensor.device)) for key, tensor in
                 (*adapter.named_parameters(), *adapter.named_buffers()) if tensor.device != device]
    if misplaced:
        raise RuntimeError(f"MTP modules did not build on requested device {device}: {misplaced}")
    return adapter
