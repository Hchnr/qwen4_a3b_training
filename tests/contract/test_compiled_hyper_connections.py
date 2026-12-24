from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.hyper_connections import compiled_hyper_connections


def test_hyper_connection_read_compiles_fixed_cuda_shapes_only(monkeypatch):
    gated_residual = pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual")
    from megatron.bridge.models.qwen.qwen4_exp.modeling import gated_residual_math

    configured = []
    invoked = []

    def fake_compile(reference, **kwargs):
        configured.append((reference, kwargs))

        def apply(*args):
            invoked.append((reference, args))
            return reference.__name__

        return apply

    monkeypatch.setattr(torch, "compile", fake_compile)
    cpu = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    cuda = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    activate = gated_residual.activate_residual_gate
    mix = gated_residual.mix_residual_streams

    with compiled_hyper_connections():
        torch.testing.assert_close(gated_residual.activate_residual_gate(cpu, 4), activate(cpu, 4))
        torch.testing.assert_close(gated_residual.mix_residual_streams(cpu, cpu, 4), mix(cpu, cpu, 4))
        assert invoked == []
        assert gated_residual.activate_residual_gate(cuda, 4) == "_activate_reference"
        assert gated_residual.mix_residual_streams(cuda, cuda, 4) == "_mix_reference"

    assert gated_residual.activate_residual_gate is activate
    assert gated_residual.mix_residual_streams is mix
    references = [gated_residual_math._activate_reference, gated_residual_math._mix_reference]
    assert [reference for reference, _ in configured] == references
    assert [reference for reference, _ in invoked] == references
    for _, config in configured:
        assert config == dict(
            backend="inductor", fullgraph=True, dynamic=False,
            options={"emulate_precision_casts": True, "triton.cudagraphs": False},
        )
