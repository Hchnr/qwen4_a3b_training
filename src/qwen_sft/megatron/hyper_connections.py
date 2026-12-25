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
def compiled_hyper_connections(*, triton_write=False, joint_projection=False, fused_grad=False,
                               replay_projection=False):
    """Use fixed-shape Inductor kernels for the two residual read functions."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling import gated_residual, gated_residual_math

    grad = nullcontext()
    if fused_grad:
        from .hc_grad import patch_hc_grad

        grad = patch_hc_grad(gated_residual)

    write = nullcontext()
    if triton_write:
        from .hc_write import patch_write

        write = patch_write(gated_residual.GatedResidualHyperConnection)
    activate = _cuda_residual_read(gated_residual_math._activate_reference, gated_residual.activate_residual_gate)
    mix = _cuda_residual_read(gated_residual_math._mix_reference, gated_residual.mix_residual_streams)
    projection = nullcontext()
    if replay_projection:
        from .hc_projection import replay_joint_projection

        projection = replay_joint_projection()
    with (
        projection,
        write,
        grad,
        _patch_joint_projection(gated_residual) if joint_projection else nullcontext(),
        patch.object(gated_residual, "activate_residual_gate", activate),
        patch.object(gated_residual, "mix_residual_streams", mix),
    ):
        yield


def _joint_projection(x, down, gate, *, owner=None):
    """Pad four gate rows to eight to keep the BF16 GEMM aligned."""
    weight = torch.cat((down, gate, torch.zeros_like(gate)))
    projected = torch.nn.functional.linear(x, weight)
    return projected[..., :256].contiguous(), projected[..., 256:260].contiguous()


def _patch_joint_projection(module):
    cls = module.GatedResidualHyperConnection
    native = cls._mix

    def mix(self, hidden_states):
        if (self.n != 4 or self.rank != 256 or self.hidden_size != 2048
                or self.block_inject_weight is None or hidden_states.dtype != torch.bfloat16
                or not hidden_states.is_cuda):
            return native(self, hidden_states)
        xn = module.gated_residual_group_rmsnorm(hidden_states, self.hc_norm.weight, self.n, self.norm_eps)
        down, logits = _joint_projection(xn, self.input_mix_weight_down.weight, self.block_inject_weight.weight, owner=self)
        up = self.input_mix_weight_up(module.activate_residual_gate(down, self.n))
        return module.mix_residual_streams(up, xn, self.n), 2.0 * torch.sigmoid(logits / self.n)

    return patch.object(cls, "_mix", mix)
