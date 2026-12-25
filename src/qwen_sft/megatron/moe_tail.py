"""Experimental checkpoint replay of bias-free TE grouped FC2 plus HybridEP combine."""

from contextlib import contextmanager
from contextvars import ContextVar
from unittest.mock import patch

import torch


def replay_moe_tail(*, reuse_size=False):
    from megatron.core.activation_policy.recompute import checkpointing
    from megatron.core.extensions.transformer_engine import TERowParallelGroupedLinear
    from megatron.core.transformer.moe import fused_a2a, token_dispatcher
    import transformer_engine.pytorch.module.grouped_linear as grouped_linear

    return _replay(
        token_dispatcher,
        fused_a2a.HybridEPCombine,
        checkpointing,
        grouped_linear,
        TERowParallelGroupedLinear,
        reuse_size=reuse_size,
    )


@contextmanager
def _replay(dispatcher, operation, checkpoint, te, fc2, *, reuse_size=False):
    manager = dispatcher._HybridEPManager
    dispatch, combine = manager.dispatch, manager.combine
    native = dispatcher.hybrid_ep_combine
    forward = fc2.forward
    gemm = te.general_grouped_gemm_for_grouped_tensor
    saved = {}
    sizes = {}
    owner = ContextVar("combine_owner")
    pending = ContextVar("replayed_projection", default=None)
    projecting = ContextVar("inside_fc2", default=False)

    class Replay(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, handle, num_permuted_tokens, pad_multiple, fused, output):
            # Routing order can differ. Backward needs this replay's handle.
            ctx.handle = handle
            ctx.num_permuted_tokens = num_permuted_tokens
            ctx.pad_multiple = pad_multiple
            ctx.fused = fused
            return output

        @staticmethod
        def backward(ctx, grad):
            return (*operation.backward(ctx, grad), None)

    def start(layer, *args, **kwargs):
        if checkpoint.is_activation_recomputing():
            if layer not in saved or pending.get() is not None:
                raise RuntimeError(
                    "Expected a single cached HybridEP output per replay"
                )
            pending.set((layer, False))
        if not reuse_size:
            return dispatch(layer, *args, **kwargs)
        if (
            kwargs.get("rank_capacity") is not None
            or layer.moe_expert_rank_capacity_factor is not None
        ):
            raise RuntimeError("Replay size requires dynamic HybridEP dispatch")
        if checkpoint.is_activation_recomputing():
            # Only reuse the allocation size. Rebuild the permutation and handle.
            n, counts = sizes.pop(layer)
            kwargs["rank_capacity"] = n
            result = dispatch(layer, *args, **kwargs)
            torch._assert_async(
                (counts == layer.tokens_per_expert).all() & ~layer.over_budget.any(),
                "HybridEP replay changed expert counts or exceeded the forward allocation",
            )
            return result
        result = dispatch(layer, *args, **kwargs)
        if checkpoint.is_checkpointing() and not torch.is_grad_enabled():
            counts = layer.tokens_per_expert.to(
                result.device, non_blocking=True
            ).clone()
            sizes[layer] = result.shape[0], counts
        return result

    def project(layer, *args, **kwargs):
        token = projecting.set(True)
        try:
            return forward(layer, *args, **kwargs)
        finally:
            projecting.reset(token)

    def grouped(*args, **kwargs):
        if not projecting.get() or pending.get() is None:
            return gemm(*args, **kwargs)
        layer, done = pending.get()
        if done or kwargs.get("layout") != "TN" or kwargs.get("bias") is not None:
            raise RuntimeError("Expected one bias-free grouped FC2 per replay")
        # TE still builds its autograd node. Only combine consumes the unused output.
        pending.set((layer, True))
        return None

    @torch.compiler.disable
    def finish(layer, *args, **kwargs):
        token = owner.set(layer)
        try:
            result = combine(layer, *args, **kwargs)
            if pending.get() is not None:
                raise RuntimeError("HybridEP failed to consume replayed projection")
            return result
        finally:
            owner.reset(token)

    def cached(x, handle, num_permuted_tokens, pad_multiple, fused):
        layer = owner.get()
        args = (x, handle, num_permuted_tokens, pad_multiple, fused)
        if checkpoint.is_activation_recomputing():
            if pending.get() != (layer, True):
                raise RuntimeError("Missing grouped projection on replay")
            pending.set(None)
            return Replay.apply(*args, saved.pop(layer))
        out = native(*args)
        if checkpoint.is_checkpointing() and not torch.is_grad_enabled():
            if layer in saved:
                raise RuntimeError("Unconsumed HybridEP output")
            saved[layer] = out.detach().clone()
        return out

    with (
        patch.object(manager, "dispatch", start),
        patch.object(manager, "combine", finish),
        patch.object(dispatcher, "hybrid_ep_combine", cached),
        patch.object(fc2, "forward", project),
        patch.object(te, "general_grouped_gemm_for_grouped_tensor", grouped),
    ):
        yield
        if saved or sizes or pending.get() is not None:
            raise RuntimeError("Incomplete MoE checkpoint replay")
