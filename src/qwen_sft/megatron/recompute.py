"""Enable the pinned Megatron stacks' activation checkpointing for Qwen4 VL."""

from copy import copy


def enable_activation_recompute(models, *, decoder_layers=None, decoder_group_size=None):
    """Replay vision blocks and the selected number of decoder blocks during backward."""
    model, = models
    language = model.language_model.decoder
    vision = model.vision_model.decoder
    if language.config.pipeline_model_parallel_size != 1 or language.config.overlap_moe_expert_parallel_comm:
        # PLE holds the current microbatch's token metadata. Replay must finish
        # before another microbatch calls PLE.prepare().
        raise ValueError("Qwen4 activation recompute requires PP=1 without EP communication overlap")

    for stack in (language, vision):
        # Bridge's construction config rejects recompute. Both built stacks
        # already implement Megatron full-layer checkpointing and FSDP reads
        # the stack configs when it registers its parameter replay hooks.
        config = copy(stack.config)
        config.recompute_granularity = "full"
        config.recompute_method = "uniform"
        config.recompute_num_layers = 1
        stack.config = config
    if decoder_layers == 0:
        language.config.recompute_granularity = None
        language.config.recompute_method = None
        language.config.recompute_num_layers = None
    elif decoder_layers is not None:
        language.config.recompute_method = "block"
        language.config.recompute_num_layers = decoder_layers
    elif decoder_group_size is not None:
        language.config.recompute_num_layers = decoder_group_size
    return models
