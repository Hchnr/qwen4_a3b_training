"""Compile the Qwen4 gated residual read without tracing the decoder."""

from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import torch


def _compile_residual_read(reference):
    return torch.compile(
        reference, backend="inductor", fullgraph=True, dynamic=False,
        options={"emulate_precision_casts": True, "triton.cudagraphs": False},
    )


def _cuda_residual_read(reference, native):
    compiled = _compile_residual_read(reference)

    # Keep the compiled functions independent of any outer language-model
    # trace. Unlike recursive disable, this still lets their kernels compile.
    @torch.compiler.disable(recursive=False)
    def run(activation, *args):
        if activation.is_cuda and activation.dtype in (torch.bfloat16, torch.float16):
            return compiled(activation, *args)
        return native(activation, *args)

    return run


@contextmanager
def compiled_hyper_connections(*, triton_write=False):
    """Use fixed-shape Inductor kernels for the two residual read functions."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling import gated_residual, gated_residual_math

    write = nullcontext()
    if triton_write:
        from .hc_write import patch_write

        write = patch_write(gated_residual.GatedResidualHyperConnection)
    activate = _cuda_residual_read(gated_residual_math._activate_reference, gated_residual.activate_residual_gate)
    mix = _cuda_residual_read(gated_residual_math._mix_reference, gated_residual.mix_residual_streams)
    with (
        write,
        patch.object(gated_residual, "activate_residual_gate", activate),
        patch.object(gated_residual, "mix_residual_streams", mix),
    ):
        yield
