"""Exercise the pinned HybridStack's actual layer loop and its replay boundaries."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.recompute import configure_qwen35_replay_segments, qwen35_grouped_replay


@pytest.mark.parametrize("retain,positions", [(0, ()), (4, ()), (6, ()), (0, (19, 21, 25))])
def test_grouped_decoder_replay_preserves_forward_and_backward(monkeypatch, retain, positions):
    from megatron.core.activation_policy.recompute import recompute
    from megatron.core.models.hybrid import hybrid_block
    from megatron.core.ssm.mlp_layer import MLPLayer

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4) / 50)
            self.calls = 0

        def forward(self, x, *, packed_seq_params, **kwargs):
            assert packed_seq_params is packed
            self.calls += 1
            return x + (x * self.weight).tanh()

    class FFN(MLPLayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.config = SimpleNamespace(cuda_graph_impl="none")
            self.weight = torch.nn.Parameter(torch.randn(4) / 50)
            self.calls = 0

        def forward(self, x, **kwargs):
            return Layer.forward(self, x, **kwargs), None

    # Only substitute the distributed CUDA RNG-checkpoint primitive. The installed
    # Core implementation chooses the groups and executes each layer and its replay.
    checkpoint_calls = []

    def cpu_checkpoint(fn, config, tp, *args, **kwargs):
        checkpoint_calls.append(1)
        return checkpoint(fn, *args, use_reentrant=True)

    monkeypatch.setattr(recompute, "precision_aware_checkpoint", cpu_checkpoint)
    dtype = torch.bfloat16 if retain or positions else torch.float32
    layers = torch.nn.ModuleList(FFN() if i % 2 else Layer() for i in range(64)).to(dtype)
    native_config = SimpleNamespace(
        recompute_method="uniform", recompute_num_layers=1 if retain or positions else 4, fp8=None, fp4=None,
        enable_mhc_connections=False, distribute_saved_activations=False,
    )
    decoder = SimpleNamespace(layers=layers, config=native_config, num_layers_per_pipeline_rank=64,
                              pg_collection=SimpleNamespace(tp=None))
    model = SimpleNamespace(language_model=SimpleNamespace(decoder=decoder))
    packed = object()
    x = torch.arange(4, dtype=dtype).requires_grad_()
    baseline = x
    for layer in layers:
        baseline = layer(baseline, packed_seq_params=packed)
        if isinstance(layer, FFN):
            baseline, _ = baseline
    reference = torch.autograd.grad(baseline.sum(), (x, *layers.parameters()))
    for layer in layers:
        layer.calls = 0

    selected_for_swiglu = []
    if retain or positions:
        from qwen_sft.megatron import swiglu_recompute

        monkeypatch.setattr(swiglu_recompute, "configure_retained_swiglu", selected_for_swiglu.extend)
    configure_qwen35_replay_segments([model], retain_mlps=retain, retain_positions=positions,
                                    recompute_swiglu=bool(retain or positions), prefix=None if retain or positions else 56)
    with qwen35_grouped_replay():
        y = hybrid_block.checkpointed_forward(
            decoder, hidden_states=x, attention_mask=None, context=None, context_mask=None,
            rotary_pos_emb=None, attention_bias=None, packed_seq_params=packed,
            use_inner_quantization_context=False,
        )
        y.sum().backward()
    torch.testing.assert_close(y, baseline, atol=0, rtol=0)
    for grad, ref in zip((x.grad, *(p.grad for p in layers.parameters())), reference, strict=True):
        torch.testing.assert_close(grad, ref, atol=0, rtol=0)
    if retain or positions:
        selected = set(positions or range(65 - 2 * retain, 64, 2))
        assert selected_for_swiglu == [layers[i] for i in sorted(selected)]
        expected = [1 if i in selected else 2 for i in range(64)]
        assert [layer.calls for layer in layers] == expected
        assert len(checkpoint_calls) == 64 - len(selected)
        layers[1] = Layer()
        with pytest.raises(ValueError, match="Unexpected Qwen3.5 MLPLayer positions"):
            configure_qwen35_replay_segments([model], retain_mlps=retain, retain_positions=positions)
    else:
        assert [layer.calls for layer in layers] == [2] * 56 + [1] * 8
        assert len(checkpoint_calls) == 14
