"""Compile the native language model inside the eager vision-language stage."""

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from unittest.mock import patch


_VISION_RERECORD_LIMIT = 2


def vision_cudagraph_microbatches(forward_step, transformer):
    """Keep the captured vision layers and their checkpoint replay in one Trees generation."""
    import torch

    if (
        transformer.pipeline_model_parallel_size != 1
        or transformer.virtual_pipeline_model_parallel_size is not None
        or transformer.overlap_moe_expert_parallel_comm
    ):
        raise ValueError("Vision CUDA Graphs require PP1 with backward immediately after each microbatch")

    @wraps(forward_step)
    def run(data_iterator, model):
        # The PP1 schedule has finished the preceding microbatch's backward.
        # Reentrant checkpoint recomputation calls the layers directly and must
        # keep using the generation that owns their saved forward tensors.
        torch.compiler.cudagraph_mark_step_begin()
        return forward_step(data_iterator, model)

    return run


@contextmanager
def _vision_cudagraph_rerecord_limit(*, copy_partition_outputs=False):
    import os

    import torch
    from torch._dynamo.utils import counters
    from torch._inductor import compile_fx, config
    from torch._inductor.cudagraph_trees import CUDAGraphTreeManager

    # This pinned build ignores the native cap when Dynamo inlines nn modules.
    # Limit only the runnable partitions compiled with our vision options,
    # including lazy backward. Keep native address/liveness checks and fallback.
    if not torch.__version__.startswith("2.12.0a0+0291f960b6"):
        raise RuntimeError("vision_layer_cudagraphs requires the pinned PyTorch 2.12.0a0+0291f960b6 Trees implementation")
    native_wrap = compile_fx.cudagraphify
    native_limit = CUDAGraphTreeManager.exceed_rerecord_limit
    inside_vision = ContextVar("inside_vision_cudagraph", default=False)
    registrations = fallback_calls = copy_calls = copy_bytes = 0
    skips_before = counters["inductor"]["cudagraph_skips"]

    @wraps(native_wrap)
    def wrap_partition(*args, **kwargs):
        nonlocal registrations
        run = native_wrap(*args, **kwargs)
        if not config.triton.cudagraphs or config.triton.cudagraph_unexpected_rerecord_limit != _VISION_RERECORD_LIMIT:
            return run
        if copy_partition_outputs and kwargs.get("mutated_input_idxs", ()):
            raise RuntimeError("vision graph partition copy does not support mutated inputs")
        registrations += 1

        @wraps(run)
        def run_vision(inputs):
            nonlocal copy_calls, copy_bytes
            token = inside_vision.set(True)
            try:
                if not copy_partition_outputs:
                    return run(inputs)
                from .vision_graph_partition_copy import isolate_partition_outputs, snapshot_partition_inputs

                input_storages = snapshot_partition_inputs(inputs, kwargs.get("constants", ()))
                outputs = run(inputs)
                isolated = isolate_partition_outputs(outputs, input_storages)
                copy_calls += 1
                copy_bytes += sum(
                    copy.numel() * copy.element_size()
                    for original, copy in zip(outputs, isolated, strict=True)
                    if isinstance(copy, torch.Tensor) and copy is not original
                )
                return isolated
            finally:
                inside_vision.reset(token)

        return run_vision

    def capped(manager, node_id, function_id):
        nonlocal fallback_calls
        if not inside_vision.get():
            return native_limit(manager, node_id, function_id)
        if manager.num_rerecord[node_id][function_id] <= _VISION_RERECORD_LIMIT:
            return False
        fallback_calls += 1
        if fallback_calls == 1:
            print(f"[vision-cudagraph] rank={os.getenv('RANK', '0')} first limit fallback "
                  f"node={node_id} function={function_id} rerecord_limit={_VISION_RERECORD_LIMIT}", flush=True)
        return True

    try:
        with (
            patch.object(compile_fx, "cudagraphify", wrap_partition),
            patch.object(CUDAGraphTreeManager, "exceed_rerecord_limit", capped),
        ):
            yield
    finally:
        skips = counters["inductor"]["cudagraph_skips"] - skips_before
        print(f"[vision-cudagraph] rank={os.getenv('RANK', '0')} partitions={registrations} "
              f"rerecord_limit={_VISION_RERECORD_LIMIT} limit_fallback_calls={fallback_calls} "
              f"process_cudagraph_skip_events={skips} partition_copy_calls={copy_calls} "
              f"partition_copy_bytes={copy_bytes}", flush=True)


@contextmanager
def megatron_compiler_boundaries(
    *, tensor_parallel: bool = False, qwen4: bool = True, torch_fsdp2: bool = False,
    overlap_shared_expert: bool = False, flex_dispatcher: bool = False, qwen35_bf16: bool = False,
    recompile_limit: int | None = None, vision_layer_cudagraphs: bool = False, fused_gdn_input: bool = False,
    vision_graph_partition_copy: bool = False,
):
    import torch
    from megatron.core import utils
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.tensor_parallel import random as tp_random
    from torch._inductor import lowering

    if vision_graph_partition_copy and not vision_layer_cudagraphs:
        raise ValueError("vision_graph_partition_copy requires vision_layer_cudagraphs")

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
        if vision_layer_cudagraphs:
            model_boundaries.enter_context(_vision_cudagraph_rerecord_limit(
                copy_partition_outputs=vision_graph_partition_copy,
            ))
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
            if qwen35_bf16 and fused_gdn_input:
                # Dynamo's mutation analysis of the packed Triton launches can
                # clone and copy back the entire read-only QKVZBA projection.
                fused_prepare = GatedDeltaNet._fused_streamed_pre_gated_delta_rule
                model_boundaries.enter_context(patch.object(
                    GatedDeltaNet, "_fused_streamed_pre_gated_delta_rule", torch.compiler.disable(fused_prepare),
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


def compile_model(models, *, dynamic=True, vision=False, vision_units=False, vlm=False, vision_layer_cudagraphs=False):
    """Compile in place so FSDP hooks, state dicts and native module types survive."""
    model, = models
    # Install exactly one level of compile entry points. Module.compile
    # preserves identity for the subsequent native FSDP2 wrapping pass.
    modules = [model] if vlm else [model.language_model]
    captured_layers = set()
    if vision_layer_cudagraphs and (dynamic or not vision or not vision_units or vlm or model.vision_model is None):
        raise ValueError("vision_layer_cudagraphs requires static native vision decoder layer compilation")
    if not vlm and vision and getattr(model, "vision_model", None) is not None:
        encoder = model.vision_model
        if vision_units:
            # Native full-recompute vision calls each layer via Module.__call__
            # in both forward and replay. Leave grid-dependent Python and the
            # checkpoint scheduler eager; specialize each tensor region by shape.
            modules.extend((encoder.patch_embed, *encoder.decoder.layers, encoder.merger))
            if vision_layer_cudagraphs:
                captured_layers = set(encoder.decoder.layers)
        else:
            modules.append(encoder)
    for module in modules:
        capture = bool(captured_layers) and module in captured_layers
        options = {"triton.cudagraphs": capture, "emulate_precision_casts": True}
        if capture:
            options["triton.cudagraph_unexpected_rerecord_limit"] = _VISION_RERECORD_LIMIT
        module.compile(
            backend="inductor",
            fullgraph=False,
            dynamic=dynamic,
            options=options,
        )
    return models
