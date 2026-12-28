"""Fail-closed runtime guards for the opt-in Qwen3.5 vision checkpoint grouping."""
import os
import torch.distributed as dist


def validate_vision_recompute_group(models, *, group_size):
    """Check the constructed decoder and real DP8/GA4 before native FSDP wrapping."""
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    if len(models) != 1:
        raise ValueError("vision group recompute requires one complete local model")
    if (not dist.is_initialized() or dist.get_world_size() != 8
            or os.environ.get("LOCAL_WORLD_SIZE") != "8" or get_num_microbatches() != 4):
        raise ValueError("vision group recompute requires actual single-node DP8 and GA4")
    model, = models
    decoder = model.vision_model.decoder
    cfg = decoder.config
    if (type(group_size) is not int or group_size not in (1, 3, 9, 27)
            or len(decoder.layers) != 27 or decoder.num_layers_per_pipeline_rank != 27
            or cfg.num_layers != 27 or cfg.pipeline_model_parallel_size != 1
            or cfg.recompute_granularity != "full" or cfg.recompute_method != "uniform"
            or cfg.recompute_num_layers != group_size
            or tuple(decoder.deepstack_visual_indexes) or len(decoder.deepstack_merger_list)
            or getattr(cfg, "fp8", None) or getattr(cfg, "cuda_graph_impl", "none") != "none"):
        raise ValueError("vision group recompute requires 27 local uniform blocks and empty deepstack")
    return models
