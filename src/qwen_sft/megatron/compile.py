"""Compile the native language model inside the eager vision-language stage."""

from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch


@contextmanager
def megatron_compiler_boundaries(
    *, tensor_parallel: bool = False, qwen4: bool = True, torch_fsdp2: bool = False,
    overlap_shared_expert: bool = False, flex_dispatcher: bool = False, qwen35_bf16: bool = False,
    recompile_limit: int | None = None,
):
    import torch
    from megatron.core import utils
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.tensor_parallel import random as tp_random
    from torch._inductor import lowering

    # Megatron creates a rank-1 temporary, then rebinds .data to the input view.
    # Inductor guards against the rebound shape before that mutation has run.
    # Packed Qwen4 searches sliced cu_seqlens. The pinned Inductor GPU lowering
    # reads a stride from its unrealized SliceView, so use native ATen search.
    searchsorted = torch.ops.aten.searchsorted.Tensor
    native_searchsorted = lowering.fallback_handler(searchsorted, add_to_fallback_set=False)
    rng_boundary = nullcontext()
    if tensor_parallel:
        # CUDA invokes the RNG callback under its initialization lock. Dynamo
        # restores RNG state while compiling, which would reacquire that lock.
        rng_boundary = patch.object(
            tp_random, "_set_cuda_rng_state", torch.compiler.disable(tp_random._set_cuda_rng_state),
        )
    with (
        ExitStack() as model_boundaries,
        patch.object(utils, "_kernel_make_viewless_tensor",
                     torch.compiler.disable(utils._kernel_make_viewless_tensor)),
        patch.dict(lowering.lowerings, {searchsorted: native_searchsorted}),
        # Resuming a traced frame after FLA's convolution misbinds the
        # receiver of Megatron's nested JIT-compiled input preparation.
        patch.object(GatedDeltaNet, "pre_gated_delta_rule",
                     torch.compiler.disable(GatedDeltaNet.pre_gated_delta_rule)),
        rng_boundary,
    ):
        if recompile_limit is not None:
            model_boundaries.enter_context(torch._dynamo.config.patch(recompile_limit=recompile_limit))
        if qwen4:
            from megatron.bridge.models.qwen.qwen4_exp.modeling import gated_residual, vl_model
            from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

            # Keep Qwen4's async MoE metadata and position-ID walk outside the compiled graph.
            synchronize = MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize
            model_boundaries.enter_context(patch.object(
                MoEAlltoAllTokenDispatcher, "_maybe_dtoh_and_synchronize", torch.compiler.disable(synchronize),
            ))
            if overlap_shared_expert:
                from megatron.core.transformer.moe.token_dispatcher import MoEFlexTokenDispatcher

                dispatcher = MoEFlexTokenDispatcher if flex_dispatcher else MoEAlltoAllTokenDispatcher
                # The shared-expert stream wait and following in-place add
                # leave a mutation on a control_deps output in AOTAutograd.
                model_boundaries.enter_context(patch.object(
                    dispatcher, "combine_postprocess",
                    torch.compiler.disable(dispatcher.combine_postprocess),
                ))
            model_boundaries.enter_context(patch.object(
                vl_model, "get_rope_index", torch.compiler.disable(vl_model.get_rope_index),
            ))
            if torch_fsdp2:
                # The pinned Triton argument analysis cannot represent the grouped
                # RMSNorm launch with static FSDP2 views. Keep the fused native kernel.
                model_boundaries.enter_context(patch.object(
                    gated_residual, "grouped_rmsnorm", torch.compiler.disable(gated_residual.grouped_rmsnorm),
                ))
        else:
            # Dynamo can resume GDN after the FLA recurrence with an unbound
            # receiver for the nested jit_fuser norm. Enter through the eager
            # dispatcher so the existing fused or unfused kernel stays intact.
            apply_gated_norm = GatedDeltaNet._apply_gated_norm
            model_boundaries.enter_context(patch.object(
                GatedDeltaNet, "_apply_gated_norm", torch.compiler.disable(apply_gated_norm),
            ))
            if qwen35_bf16 and torch.__version__.split(".")[:2] == ["2", "16"]:
                from transformer_engine.pytorch import Linear

                # TE packs linear metadata into a value-opaque constant. Torch
                # 2.16 cannot construct that object from Dynamo's symbolic ints.
                # Use TE's native autograd path, then resume compiling the caller.
                model_boundaries.enter_context(patch.object(
                    Linear, "forward", torch.compiler.disable(Linear.forward),
                ))
        yield


def compile_model(models, *, dynamic=True, vision=False, vision_units=False, vlm=False):
    """Compile in place so FSDP hooks, state dicts and native module types survive."""
    model, = models
    # Install exactly one level of compile entry points. Module.compile
    # preserves identity for the subsequent native FSDP2 wrapping pass.
    modules = [model] if vlm else [model.language_model]
    if not vlm and vision and getattr(model, "vision_model", None) is not None:
        encoder = model.vision_model
        if vision_units:
            # Native full-recompute vision calls each layer via Module.__call__
            # in both forward and replay. Leave grid-dependent Python and the
            # checkpoint scheduler eager; specialize each tensor region by shape.
            modules.extend((encoder.patch_embed, *encoder.decoder.layers, encoder.merger))
        else:
            modules.append(encoder)
    for module in modules:
        module.compile(
            backend="inductor",
            fullgraph=False,
            dynamic=dynamic,
            options={"triton.cudagraphs": False, "emulate_precision_casts": True},
        )
    return models
