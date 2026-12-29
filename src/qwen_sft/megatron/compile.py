"""Compile the native language model inside the eager vision-language stage."""

from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch


@contextmanager
def flash_next_eager_chunked_ce_boundary():
    """Keep the opt-in recomputing CE outside the compiled language graph.

    Its custom backward calls ``requires_grad_`` and ``autograd.grad``, which
    the pinned Dynamo cannot capture.  This boundary does not change the CE,
    skip labels or suppress its autograd; it only makes the break explicit.
    """
    import torch
    from .flash_next import chunked_ce

    original = chunked_ce.chunked_native_ce
    with patch.object(chunked_ce, "chunked_native_ce", torch.compiler.disable(original)):
        yield


@contextmanager
def megatron_compiler_boundaries(
    *, tensor_parallel: bool = False, qwen4: bool = True, torch_fsdp2: bool = False,
    overlap_shared_expert: bool = False, flex_dispatcher: bool = False,
    flash_next_eager_chunked_ce: bool = False,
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
        if flash_next_eager_chunked_ce:
            model_boundaries.enter_context(flash_next_eager_chunked_ce_boundary())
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
        yield


def compile_model(models, *, dynamic=True, vision=False):
    """Keep the vision encoder and indexed embedding splice outside Dynamo."""
    model, = models
    # The in-place API keeps Megatron's module type, parameter objects and
    # checkpoint keys. It also enters through Module.__call__ so native hooks
    # registered by the distributed wrapper still run on the first invocation.
    # Compiling the enclosing VL stage loses gradients at the visual stem.
    model.language_model.compile(
        backend="inductor",
        fullgraph=False,
        dynamic=dynamic,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )
    if vision and getattr(model, "vision_model", None) is not None:
        model.vision_model.compile(
            backend="inductor",
            fullgraph=False,
            dynamic=dynamic,
            options={"triton.cudagraphs": False, "emulate_precision_casts": True},
        )
    return models
