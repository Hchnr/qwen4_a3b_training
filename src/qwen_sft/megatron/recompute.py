"""Enable the pinned Megatron stacks' activation checkpointing for Qwen4 VL."""

from copy import copy
from functools import partial
from itertools import groupby
from types import SimpleNamespace
from unittest.mock import patch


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


def configure_qwen35_replay_segments(
    models, *, prefix=None, retain_mlps=0, retain_positions=(), retain_mixers=(),
    recompute_swiglu=False, recompute_ffn_norm=False,
):
    """Partition only the native replay loop, never the registered FSDP modules."""
    model, = models
    decoder = model.language_model.decoder
    layers = tuple(decoder.layers)
    num_positions = len(layers)
    if num_positions not in (64, 128) or decoder.num_layers_per_pipeline_rank != num_positions:
        raise ValueError("Grouped dense Qwen replay expects one complete 64- or 128-position Hybrid decoder")

    # Segment views point at the original layer objects. Their FSDP hooks, absolute
    # layer numbers, initialized parameters and checkpoint names are unchanged.
    tail_config = copy(decoder.config)
    tail_config.recompute_method = "block"
    if retain_mlps or retain_positions or retain_mixers:
        from megatron.core.ssm.mlp_layer import MLPLayer

        positions = [i for i, layer in enumerate(layers) if isinstance(layer, MLPLayer)]
        if positions != list(range(1, num_positions, 2)):
            raise ValueError(f"Unexpected dense Qwen MLPLayer positions: {positions}")
        selected_ffns = set(retain_positions or (positions[-retain_mlps:] if retain_mlps else ()))
        if (retain_mlps and retain_positions) or not selected_ffns.issubset(positions):
            raise ValueError("Only explicit Qwen3.5 MLPLayer positions can be retained")
        if retain_mixers:
            from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
            from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

            keep_mixers = set(retain_mixers)
            if not keep_mixers.issubset(range(0, num_positions, 2)):
                raise ValueError("Only even dense Qwen Hybrid positions are mixers")
            # Keep one native checkpointed_forward call per mixer/FFN pair for
            # both 16K all-FFN trials. block/0 saves both; block/1 keeps only the FFN.
            direct = copy(tail_config)
            direct.recompute_num_layers = 0
            tail_config.recompute_num_layers = 1
            spans = []
            for i in range(0, num_positions, 2):
                expected = Qwen3VLSelfAttention if i % 8 == 6 else GatedDeltaNet
                if not isinstance(getattr(layers[i], "self_attention", None), expected):
                    raise ValueError(f"Expected {expected.__name__} at dense Qwen decoder position {i}")
                if i in keep_mixers and i + 1 not in selected_ffns:
                    # The native block policy replays a prefix. Split this pair
                    # to keep the mixer but replay its FFN.
                    spans.extend(((direct, layers[i:i+1]), (decoder.config, layers[i+1:i+2])))
                else:
                    replay_mixer = tail_config if i + 1 in selected_ffns else decoder.config
                    spans.append((direct if i in keep_mixers else replay_mixer, layers[i:i+2]))
        elif retain_positions:
            tail_config.recompute_num_layers = 0
            # Every replayed span uses the original uniform/1 policy. A
            # native block/0 span saves the selected FFN activations for backward.
            spans = [
                (tail_config if keep else decoder.config, tuple(layer for _, layer in group))
                for keep, group in groupby(enumerate(layers), key=lambda item: item[0] in selected_ffns)
            ]
        else:
            # Each tail segment contains a mixer and its FFN. Native block/1
            # checkpoints the mixer alone, retaining the FFN's activations.
            prefix = positions[-retain_mlps] - 1
            tail_config.recompute_num_layers = 1
            spans = [(decoder.config, layers[:prefix])]
            spans.extend((tail_config, layers[i:i+2]) for i in range(prefix, len(layers), 2))
        if recompute_ffn_norm:
            from .ffn_norm_replay import configure_retained_ffn_norm

            configure_retained_ffn_norm(layers[i] for i in sorted(selected_ffns))
        if recompute_swiglu:
            from .swiglu_recompute import configure_retained_swiglu

            configure_retained_swiglu(layers[i] for i in sorted(selected_ffns))
    else:
        tail_config.recompute_num_layers = 0
        spans = [(decoder.config, layers[:prefix]), (tail_config, layers[prefix:])]
    decoder._qwen35_replay_segments = tuple(
        SimpleNamespace(config=config, layers=segment, num_layers_per_pipeline_rank=len(segment),
                        pg_collection=decoder.pg_collection)
        for config, segment in spans if segment
    )
    return models


def _forward_replay_segments(native_forward, decoder, *, hidden_states, **kwargs):
    segments = getattr(decoder, "_qwen35_replay_segments", None)
    if segments is None:
        return native_forward(decoder, hidden_states=hidden_states, **kwargs)
    # The pinned Qwen3.5 SFT decoder has no cross-attention or feature extraction.
    if kwargs.get("context") is not None or kwargs.get("extract_layer_indices"):
        raise ValueError("Grouped dense Qwen replay expects the language-only decoder boundary")
    for segment in segments:
        hidden_states = native_forward(segment, hidden_states=hidden_states, **kwargs)
    return hidden_states


def qwen35_grouped_replay():
    """Keep the upstream layer runner and RNG checkpoint logic for each segment."""
    from megatron.core.models.hybrid import hybrid_block

    return patch.object(
        hybrid_block, "checkpointed_forward", partial(_forward_replay_segments, hybrid_block.checkpointed_forward),
    )
