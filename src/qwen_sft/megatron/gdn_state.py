"""Reuse FLA chunk intermediates from checkpoint replay in its paired backward."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from unittest.mock import patch


@dataclass
class _State:
    w: object
    h: object
    v_new: object
    chunk_size: int
    state_v_first: bool


@contextmanager
def reuse_gdn_state():
    from megatron.core.activation_policy.recompute import checkpointing

    chunk = import_module("fla.ops.gated_delta_rule.chunk")
    function = chunk.ChunkGatedDeltaRuleFunction
    native_forward, native_backward = function.forward, function.backward
    native_h, native_wu = chunk.chunk_gated_delta_rule_fwd_h, chunk.recompute_w_u_fwd
    active = ContextVar("fla_gdn_replay_call", default=None)

    @wraps(native_forward)
    def forward(ctx, *args):
        # Save on this native Function invocation. Qwen3.5 passes an externally
        # normalized K, which can alias another call or be rewrapped by autograd.
        token = active.set(ctx if checkpointing.is_activation_recomputing() else None)
        try:
            return native_forward(ctx, *args)
        finally:
            active.reset(token)

    @wraps(native_backward)
    def backward(ctx, *args):
        saved = getattr(ctx, "_qwen_sft_gdn_state", None)
        if saved is not None:
            del ctx._qwen_sft_gdn_state
        token = active.set(saved)
        try:
            return native_backward(ctx, *args)
        finally:
            active.reset(token)

    def state(**args):
        u = args["u"]
        if isinstance(u, _State):
            if (u is not active.get() or u.w is not args["w"] or u.chunk_size != args["chunk_size"]
                    or u.state_v_first != args["state_v_first"] or args["initial_state"] is not None
                    or args["output_final_state"]):
                raise RuntimeError("Mismatched FLA replay state")
            return u.h, u.v_new, None
        result = native_h(**args)
        ctx = active.get()
        if (ctx is not None and not isinstance(ctx, _State) and args["initial_state"] is None
                and not args["output_final_state"] and args["cu_seqlens"] is not None):
            ctx._qwen_sft_gdn_state = _State(args["w"], result[0], result[1],
                                             args["chunk_size"], args["state_v_first"])
        return result

    def wu(**args):
        saved = active.get()
        if isinstance(saved, _State):
            # Only native chunk.py's backward imports this alias. Its u is used
            # solely by fwd_h; the original forward uses chunk_fwd.py's own alias.
            return saved.w, saved
        return native_wu(**args)

    with (
        patch.object(function, "forward", staticmethod(forward)),
        patch.object(function, "backward", staticmethod(backward)),
        patch.object(chunk, "chunk_gated_delta_rule_fwd_h", state),
        patch.object(chunk, "recompute_w_u_fwd", wu),
    ):
        yield
