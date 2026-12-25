"""Reuse FLA chunk intermediates from checkpoint replay in its paired backward."""

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from unittest.mock import patch


@dataclass
class _State:
    w: object
    h: object
    v_new: object
    g: object
    cu: object
    indices: object
    chunk_size: int
    state_v_first: bool

    def matches(self, args):
        return (
            self.g is args["g"]
            and self.cu is args["cu_seqlens"]
            and self.indices is args["chunk_indices"]
        )


@contextmanager
def reuse_gdn_state():
    from megatron.core.activation_policy.recompute import checkpointing

    chunk = import_module("fla.ops.gated_delta_rule.chunk")
    native_h = chunk.chunk_gated_delta_rule_fwd_h
    native_wu = chunk.recompute_w_u_fwd

    def state(**args):
        saved = args["u"]
        if isinstance(saved, _State):
            if (
                not saved.matches(args)
                or args["initial_state"] is not None
                or saved.chunk_size != args["chunk_size"]
                or saved.state_v_first != args["state_v_first"]
                or args["output_final_state"]
                or saved.w is not args["w"]
            ):
                raise RuntimeError("Mismatched FLA replay state")
            return saved.h, saved.v_new, None
        result = native_h(**args)
        if (
            checkpointing.is_activation_recomputing()
            and args["initial_state"] is None
            and not args["output_final_state"]
            and args["cu_seqlens"] is not None
        ):
            # FLA saves the normalized key in its autograd context. Keep the
            # cache local to that tensor, with no process-wide tensor registry.
            k = args["k"]
            if hasattr(k, "_qwen_sft_gdn_state"):
                raise RuntimeError("Reused key in FLA replay")
            k._qwen_sft_gdn_state = _State(
                args["w"],
                result[0],
                result[1],
                args["g"],
                args["cu_seqlens"],
                args["chunk_indices"],
                args["chunk_size"],
                args["state_v_first"],
            )
        return result

    def wu(**args):
        k = args["k"]
        saved = getattr(k, "_qwen_sft_gdn_state", None)
        if saved is not None:
            del k._qwen_sft_gdn_state
            if saved.matches(args):
                # In the pinned FLA backward, u is consumed only by fwd_h.
                return saved.w, saved
        return native_wu(**args)

    with (
        patch.object(chunk, "chunk_gated_delta_rule_fwd_h", state),
        patch.object(chunk, "recompute_w_u_fwd", wu),
    ):
        yield
