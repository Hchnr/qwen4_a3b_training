"""Shorten the lifetime of the pinned Megatron all-to-all dispatch maps."""

from functools import wraps
from unittest.mock import patch


def release_dispatch_maps():
    """Drop completed Qwen4 training dispatches' references to TE permutation state."""
    import torch
    from megatron.core.transformer.moe.moe_layer import InferenceMode, MoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    native = MoELayer.postprocess

    @wraps(native)
    def postprocess(self, *args, **kwargs):
        output = native(self, *args, **kwargs)
        dispatcher = self.token_dispatcher
        cfg = self.config
        # The original checkpointed forward also runs in training mode, under
        # no_grad. CUDA graphs and split execution can reuse dispatcher state.
        if (
            type(dispatcher) is not MoEAlltoAllTokenDispatcher
            or not self.training
            or torch.is_inference_mode_enabled()
            or InferenceMode.is_active()
            or self.fwd_execution_map != ["route", "expert_compute", "postprocess"]
            or cfg.cuda_graph_impl != "none"
            or cfg.moe_training_matches_inference
            or cfg.overlap_moe_expert_parallel_comm
            or cfg.moe_shared_expert_overlap
            or cfg.moe_token_dispatcher_type != "alltoall"
            or not cfg.moe_permute_fusion
            or cfg.moe_router_padding_for_quantization
            or cfg.moe_expert_capacity_factor is not None
            or cfg.batch_invariant_mode
            or cfg.expert_model_parallel_size != 8
            or cfg.expert_tensor_parallel_size != 1
            or cfg.tensor_model_parallel_size != 1
            or cfg.moe_router_topk != 8
            or cfg.num_moe_experts != 256
            or dispatcher.drop_and_pad
            or dispatcher.probs is not None
        ):
            return output

        mask = dispatcher.routing_map
        rows = dispatcher.reversed_local_input_permutation_mapping
        if (
            isinstance(mask, torch.Tensor)
            and mask.dtype == torch.bool
            and mask.ndim == 2
            and mask.size(1) == cfg.num_moe_experts
            and isinstance(rows, torch.Tensor)
            and rows.dtype == torch.int32
            and rows.shape == (mask.size(0), 2 * mask.size(1) + 1)
        ):
            # combine_postprocess has unpermuted the tokens. TE backward owns
            # its saved row IDs independently. Never mutate their storage.
            dispatcher.routing_map = None
            dispatcher.reversed_local_input_permutation_mapping = None
        return output

    return patch.object(MoELayer, "postprocess", postprocess)
