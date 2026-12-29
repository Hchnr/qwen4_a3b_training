"""Activation replay setup for the explicit Flash-Next loss paths.

Call before FSDP wrapping. The implementation uses Megatron's checkpoint RNG
tracker. Real CUDA, FSDP unshard/reshard and distributed resume still require
integration tests; this module does not enable the production recipe.
"""

from copy import copy

import torch


def _megatron_checkpoint(config, tp_group):
    """Return a single-layer checkpoint callable with Megatron's RNG handling."""
    if tp_group is None:
        raise ValueError('Flash-Next checkpoint requires an explicit TP process group')
    if getattr(config, 'fp8', None) or getattr(config, 'fp4', None):
        raise ValueError('Flash-Next checkpoint supports BF16 without FP8/FP4')
    from megatron.core.activation_policy.recompute.checkpointing import precision_aware_checkpoint

    def run(function, hidden):
        if not torch.is_grad_enabled():
            return function(hidden)
        if not isinstance(hidden, torch.Tensor) or not hidden.requires_grad:
            raise ValueError('reentrant checkpoint requires a grad-enabled tensor input')
        return precision_aware_checkpoint(function, config, tp_group, hidden,
                                           distribute_saved_activations=False)
    return run


def enable_flash_next_recompute(models, *, vision=True, mtp=True, stride=1):
    """Configure explicit per-layer replay while leaving all PLE layers eager.

    QSA layer checkpoint closures must explicitly return both hidden and KL.
    ``stride`` selects every Nth non-PLE layer in decoder order. This is an
    experimental memory/compute tradeoff: it is not a guarantee that a given
    sequence length or model fits. Vision and MTP can be controlled separately.
    Only the MTP transformer layer is checkpointed, so the MTP fusion and final
    mixer remain eager in their owning FSDP unit. Vision keeps its native
    TransformerBlock checkpoint path and an independent copied configuration.
    """
    if type(stride) is not int or not 1 <= stride <= 64:
        raise ValueError('Flash-Next recompute stride must be an integer from 1 to 64')
    if type(vision) is not bool or type(mtp) is not bool:
        raise ValueError('Flash-Next vision and MTP recomputation flags must be booleans')
    from megatron.core.transformer.transformer_layer import TransformerLayer

    if len(models) != 1:
        raise ValueError('Flash-Next recompute requires one PP=1 model stage')
    model, = models
    language = model.language_model
    decoder = language.decoder
    config = language.config
    layers = tuple(decoder.layers)
    if (not layers or any(not isinstance(layer, TransformerLayer) for layer in layers)
            or config.pipeline_model_parallel_size != 1 or config.context_parallel_size != 1
            or config.tensor_model_parallel_size != 1
            or getattr(config, 'overlap_moe_expert_parallel_comm', False)):
        raise ValueError('Flash-Next recompute requires TP=PP=CP=1 TransformerLayer units without EP overlap')
    qsa = tuple(getattr(language, 'flash_qsa_layer_indices', ()))
    if (not qsa or len(set(qsa)) != len(qsa)
            or any(type(i) is not int or i < 0 or i >= len(layers) for i in qsa)):
        raise ValueError('Flash-Next recompute requires valid QSA layer indices')
    ple = tuple(i for i, layer in enumerate(layers) if getattr(layer, 'per_layer_embedding', None) is not None)
    if set(qsa) & set(ple):
        raise ValueError('Flash-Next QSA replay cannot include a PLE layer')
    if mtp:
        mtp_decoder = model.mtp.decoder
        if (not mtp_decoder.qsa_auxiliary or len(mtp_decoder.layers) != 1
                or not isinstance(mtp_decoder.layers[0], TransformerLayer)):
            raise ValueError('Flash-Next MTP replay requires one explicit-QSA TransformerLayer unit')
    if vision and (not hasattr(model.vision_model, 'decoder')
                   or not hasattr(model.vision_model.decoder, 'config')):
        raise ValueError('Flash-Next vision replay requires a native vision decoder')
    group = getattr(language.pg_collection, 'tp', None)
    checkpoint_fn = _megatron_checkpoint(config, group)
    # The native collector inspects the stack config before FSDP wraps it. It
    # marks nested recompute regions while our explicit stack controls which
    # individual layers actually replay. The PLE unit is excluded below.
    decoder_config = copy(decoder.config)
    decoder_config.recompute_granularity = 'full'
    decoder_config.recompute_method = 'uniform'
    decoder_config.recompute_num_layers = 1
    decoder.config = decoder_config
    language.flash_non_recomputable_indices = ple
    eligible = tuple(i for i in range(len(layers)) if i not in ple)
    language.flash_checkpoint_indices = eligible[::stride]
    language.flash_checkpoint_fn = checkpoint_fn
    if mtp:
        model.mtp.decoder.flash_checkpoint_fn = checkpoint_fn
    if vision:
        vision_config = copy(model.vision_model.decoder.config)
        vision_config.recompute_granularity = 'full'
        vision_config.recompute_method = 'uniform'
        vision_config.recompute_num_layers = 1
        model.vision_model.decoder.config = vision_config
    return models
