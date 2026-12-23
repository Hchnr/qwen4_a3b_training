"""Compile the native vision-language model without changing its parameter layout."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def megatron_compiler_boundaries(*, tensor_parallel: bool = False):
    import torch
    from megatron.bridge.models.qwen.qwen4_exp.modeling import vl_model
    from megatron.core import utils
    from megatron.core.models.common.language_module.language_module import LanguageModule
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.tensor_parallel import random as tp_random
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from torch._inductor import lowering

    # Megatron creates a rank-1 temporary, then rebinds .data to the input view.
    # Inductor guards against the rebound shape before that mutation has run.
    # Packed Qwen4 searches sliced cu_seqlens. The pinned Inductor GPU lowering
    # reads a stride from its unrealized SliceView, so use native ATen search.
    searchsorted = torch.ops.aten.searchsorted.Tensor
    native_searchsorted = lowering.fallback_handler(searchsorted, add_to_fallback_set=False)
    with (
        patch.object(utils, "_kernel_make_viewless_tensor",
                     torch.compiler.disable(utils._kernel_make_viewless_tensor)),
        patch.dict(lowering.lowerings, {searchsorted: native_searchsorted}),
        # Resuming a traced frame after FLA's convolution misbinds the
        # receiver of Megatron's nested JIT-compiled input preparation.
        patch.object(GatedDeltaNet, "pre_gated_delta_rule",
                     torch.compiler.disable(GatedDeltaNet.pre_gated_delta_rule)),
        # Keep asynchronous host metadata copies, record_stream, and their
        # event synchronization together outside AOT functionalization.
        patch.object(MoEAlltoAllTokenDispatcher, "_maybe_dtoh_and_synchronize",
                     torch.compiler.disable(MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize)),
        # Packed multimodal position construction walks token IDs in Python.
        # Tracing that walk specializes the graph on individual token values.
        patch.object(vl_model, "get_rope_index", torch.compiler.disable(vl_model.get_rope_index)),
        ExitStack() as tp_boundaries,
    ):
        if tensor_parallel:
            # CUDA invokes the RNG callback under its initialization lock. Dynamo
            # restores RNG state while compiling, which would reacquire that lock.
            tp_boundaries.enter_context(patch.object(
                tp_random, "_set_cuda_rng_state", torch.compiler.disable(tp_random._set_cuda_rng_state),
            ))
            # Keep the native vocabulary-shard reductions and indexing together
            # outside Inductor GPU autotuning at large packed shapes.
            tp_boundaries.enter_context(patch.object(
                LanguageModule, "compute_language_model_loss",
                torch.compiler.disable(LanguageModule.compute_language_model_loss),
            ))
        yield


def compile_model(models):
    """Install Dynamo at the complete Qwen4 VL stage's call boundary."""
    model, = models
    # The in-place API keeps Megatron's module type, parameter objects and
    # checkpoint keys. It also enters through Module.__call__ so native hooks
    # registered by the distributed wrapper still run on the first invocation.
    # Vision metadata, expert exchanges and pinned kernels may break the graph.
    model.compile(
        backend="inductor",
        fullgraph=False,
        dynamic=True,
        options={"triton.cudagraphs": False},
    )
    return models
