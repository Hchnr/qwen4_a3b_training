"""Compile the native vision-language model without changing its parameter layout."""

from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def megatron_compiler_boundaries():
    import torch
    from megatron.core import utils

    # Megatron creates a rank-1 temporary, then rebinds .data to the input view.
    # Inductor guards against the rebound shape before that mutation has run.
    with patch.object(utils, "_kernel_make_viewless_tensor",
                      torch.compiler.disable(utils._kernel_make_viewless_tensor)):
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
