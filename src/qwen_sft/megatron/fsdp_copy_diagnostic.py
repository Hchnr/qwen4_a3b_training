"""Opt-in NVTX metadata for FSDP2 reduce-scatter copy-in, with no GPU work.

Microbatch is the forward invocation ordinal modulo GA, a valid association only
for the verified PP1 immediate-backward schedule. It is not an autograd tag.
Markers and Python metadata collection perturb timing; do not use for MFU.
"""

from contextlib import contextmanager
from functools import wraps
import json
from unittest.mock import patch

import torch


def _tensor_metadata(tensor, world_size):
    shape = tuple(tensor.shape)
    dim0 = shape[0] if shape else None
    divisible = None if dim0 is None else dim0 % world_size == 0
    return {
        "shape": shape, "stride": tuple(tensor.stride()), "dtype": str(tensor.dtype),
        "contiguous": tensor.is_contiguous(), "numel": tensor.numel(),
        "dim0_divisible": divisible,
        "needs_dim0_padding": None if divisible is None else not divisible,
    }


def _metadata(grads, output, world_size, rank, forward_ordinal, ga, call):
    if world_size < 1:
        raise ValueError("world_size must be positive")
    inputs = [_tensor_metadata(t, world_size) for t in grads]
    # This is a shape/dtype screen only: no storage, ownership, predivide,
    # stream/lifetime or autograd semantics have been established.
    candidate = (len(inputs) == 1 and inputs[0]["dim0_divisible"] is True
                 and inputs[0]["contiguous"] and inputs[0]["dtype"] == str(output.dtype)
                 and inputs[0]["numel"] == output.numel())
    return {
        "v": 1, "rank": rank, "call": call, "forward_ordinal": forward_ordinal,
        "microbatch_inferred": None if forward_ordinal is None or ga is None else forward_ordinal % ga,
        "ga": ga, "world_size": world_size, "group_size": len(inputs),
        "input": inputs, "output_dtype": str(output.dtype), "output_numel": output.numel(),
        "single_tensor_layout_candidate_only": candidate,
    }


@contextmanager
def fsdp_copy_diagnostic(forward_step, *, rank, get_ga, collectives=None, push=None, pop=None):
    """Wrap native copy-in and return an instrumented forward function.

    Caller must establish PP1 immediate-backward and pass a positive fixed GA.
    A rank-filtered caller should avoid invoking this context for other ranks.
    """
    if collectives is None:
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives as collectives
    push = torch.cuda.nvtx.range_push if push is None else push
    pop = torch.cuda.nvtx.range_pop if pop is None else pop
    native = collectives.foreach_reduce_scatter_copy_in
    forward_ordinal = None
    ga = None
    calls = 0

    @wraps(forward_step)
    def record_forward(*args, **kwargs):
        nonlocal forward_ordinal, ga
        current_ga = get_ga()
        if current_ga < 1 or (ga is not None and current_ga != ga):
            raise ValueError("FSDP copy diagnostic requires positive fixed GA")
        ga = current_ga
        forward_ordinal = 0 if forward_ordinal is None else forward_ordinal + 1
        return forward_step(*args, **kwargs)

    @wraps(native)
    def record_copy(grads, output, world_size):
        nonlocal calls
        calls += 1
        meta = _metadata(grads, output, world_size, rank, forward_ordinal, ga, calls)
        push("qwen_fsdp_rs_copy " + json.dumps(meta, separators=(",", ":")))
        try:
            return native(grads, output, world_size)
        finally:
            pop()

    with patch.object(collectives, "foreach_reduce_scatter_copy_in", record_copy):
        yield record_forward
