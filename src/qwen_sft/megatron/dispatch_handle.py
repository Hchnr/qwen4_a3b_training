"""Reuse pinned HybridEP metadata, never the expert inputs or route probabilities."""

from contextlib import contextmanager
from contextvars import ContextVar
from unittest.mock import patch

import torch


@contextmanager
def reuse_dispatch_handle():
    from megatron.core.activation_policy.recompute import checkpointing
    from megatron.core.transformer.moe import fused_a2a, token_dispatcher

    with _patch_handle(token_dispatcher._HybridEPManager, fused_a2a, checkpointing):
        yield


@contextmanager
def _patch_handle(manager, backend, checkpoint):
    operation = backend.HybridEPDispatch
    native = operation.forward
    dispatch = manager.dispatch
    current = ContextVar("hybridep_manager", default=None)
    saved = {}

    def start(layer, *args, **kwargs):
        token = current.set(layer)
        try:
            return dispatch(layer, *args, **kwargs)
        finally:
            current.reset(token)

    def forward(ctx, *args):
        layer = current.get()
        if layer is None:
            return native(ctx, *args)
        # The pinned HybridEPDispatch.apply passes 15 positional arguments.
        if len(args) != 15 or args[13] is None or args[10] is not None:
            raise RuntimeError("Handle reuse requires dynamic compact HybridEP routing")
        x, probs, experts, fused, pad, indices, total = (
            args[i] for i in (0, 2, 4, 9, 11, 13, 14)
        )
        if checkpoint.is_activation_recomputing():
            n, counts, handle, routes = saved.pop(layer)
            torch._assert_async(
                (routes == indices).all(), "HybridEP replay route changed"
            )
            ctx.handle = handle
            ctx.fused = fused
            ctx.pad_multiple = pad
            # Re-dispatch current activations and probabilities in the cached
            # order. Both native backward functions consume this same handle.
            hidden, weights, scale, _, _ = (
                backend._hybrid_ep_buffer.dispatch_with_permute(
                    hidden=x,
                    probs=probs,
                    scaling_factor=None,
                    handle=handle,
                    num_permuted_tokens=n,
                    pad_multiple=pad,
                    non_blocking=True,
                    fuse_permute_dispatch=fused,
                    num_of_experts_per_rank=experts,
                    topk_idx=indices,
                    num_of_experts=total,
                )
            )
            if weights is None or scale is not None or hidden.shape[0] != n:
                raise RuntimeError("Unexpected HybridEP replay output")
            return hidden, weights, None, counts, handle

        result = native(ctx, *args)
        if checkpoint.is_checkpointing():
            if layer in saved:
                raise RuntimeError("Unconsumed HybridEP handle")
            saved[layer] = (
                result[0].shape[0],
                result[3].detach().clone(),
                result[4],
                indices.detach().clone(),
            )
        return result

    with (
        patch.object(manager, "dispatch", start),
        patch.object(operation, "forward", staticmethod(forward)),
    ):
        yield
        if saved:
            raise RuntimeError("Incomplete HybridEP handle replay")
