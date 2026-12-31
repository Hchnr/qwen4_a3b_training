"""Experimental real MTP construction on the PP2 final stage only."""

from copy import copy

import torch

from .mtp import MTPInputFusion
from .mtp_decoder import MTPAdapter, MTPDecoder, _qsa_layer_submodules


def build_pp2_mtp_adapter(config, *, pg_collection, device, name='mtp'):
    """Build the existing QSA/MoE MTP with local layer number one.

    Pinned HyperConnectionTransformerLayer does not expose the Core
    ``add_layer_offset`` / ``is_mtp_layer`` options.  The MTP baseline uses
    local layer number one; on PP2 stage 1 pass a pre-offset value, then fail
    if Core did not construct the exact same final layer number.  Its regular
    TP/EP process groups still come from the real PP2 collection.
    """
    from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import GatedResidualOutputMixer
    from .qsa_attention import FlashNextQSAAttention
    from .qsa_layer import FlashNextQSAMTPLayer

    if (pg_collection is None or getattr(pg_collection, 'pp', None) is None
            or pg_collection.pp.size() != 2 or pg_collection.pp.rank() != 1
            or config.pipeline_model_parallel_size != 2
            or config.tensor_model_parallel_size != 1 or config.context_parallel_size != 1
            or config.expert_tensor_parallel_size != 1 or config.num_layers != 48
            or config.num_layers_in_first_pipeline_stage is not None
            or config.num_layers_in_last_pipeline_stage is not None
            or config.virtual_pipeline_model_parallel_size is not None
            or config.account_for_embedding_in_pipeline_split
            or config.account_for_loss_in_pipeline_split
            or config.pipeline_model_parallel_layout is not None
            or not config.num_moe_experts or not config.qsa_indexer_n_heads
            or config.mhc_num_residual_streams != 4 or config.mhc_variant != 'gated_residual'
            or config.enable_mhc_connections or config.mtp_num_layers is not None
            or config.moe_router_load_balancing_type != 'none' or config.moe_aux_loss_coeff != 0):
        raise ValueError('unsupported PP2 MTP stage, layout or transformer configuration')
    # The pinned spec factory has a PP1 guard, but constructs global specs.
    view = copy(config)
    view.pipeline_model_parallel_size = 1
    view.virtual_pipeline_model_parallel_size = None
    submodules = _qsa_layer_submodules(view)
    submodules.self_attention.module = FlashNextQSAAttention
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    elif device.type in ('cpu', 'meta'):
        device = torch.device(device.type)
    with torch.device(device):
        layer = FlashNextQSAMTPLayer(config=config, submodules=submodules, layer_number=1 - 24,
                                      pg_collection=pg_collection, name=f'{name}.decoder.layers.0')
        if layer.layer_number != 1:
            raise RuntimeError('PP2 MTP must retain the original local layer number')
        layer.self_attention.indexer.requires_grad_(True)
        mixer = GatedResidualOutputMixer(config)
        fusion = MTPInputFusion(config.hidden_size, hc_count=4, eps=config.layernorm_epsilon,
                                dtype=config.params_dtype)
    adapter = MTPAdapter(fusion, MTPDecoder(layer, mixer, qsa_auxiliary=True))
    if any(tensor.device != device for tensor in (*adapter.parameters(), *adapter.buffers())):
        raise RuntimeError('PP2 MTP did not build on the requested device')
    return adapter
