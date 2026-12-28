"""Exercise the pinned HybridStack's actual layer loop and its replay boundaries."""

from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.recompute import configure_qwen35_replay_prefix, qwen35_grouped_replay


def test_grouped_decoder_replay_preserves_forward_and_backward(monkeypatch):
    from megatron.core.activation_policy.recompute import recompute
    from megatron.core.models.hybrid import hybrid_block

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4) / 50)
            self.calls = 0

        def forward(self, x, *, packed_seq_params, **kwargs):
            assert packed_seq_params is packed
            self.calls += 1
            return x + (x * self.weight).tanh()

    # Only substitute the distributed CUDA RNG-checkpoint primitive. The installed
    # Core implementation chooses the groups and executes each layer and its replay.
    checkpoint_calls = []

    def cpu_checkpoint(fn, config, tp, *args, **kwargs):
        checkpoint_calls.append(1)
        return checkpoint(fn, *args, use_reentrant=True)

    monkeypatch.setattr(recompute, "precision_aware_checkpoint", cpu_checkpoint)
    layers = torch.nn.ModuleList(Layer() for _ in range(64))
    native_config = SimpleNamespace(
        recompute_method="uniform", recompute_num_layers=4, fp8=None, fp4=None,
        enable_mhc_connections=False, distribute_saved_activations=False,
    )
    decoder = SimpleNamespace(layers=layers, config=native_config, num_layers_per_pipeline_rank=64,
                              pg_collection=SimpleNamespace(tp=None))
    model = SimpleNamespace(language_model=SimpleNamespace(decoder=decoder))
    packed = object()
    x = torch.arange(4, dtype=torch.float32).requires_grad_()
    baseline = x
    for layer in layers:
        baseline = layer(baseline, packed_seq_params=packed)
    reference = torch.autograd.grad(baseline.sum(), (x, *layers.parameters()))
    for layer in layers:
        layer.calls = 0

    configure_qwen35_replay_prefix([model], count=56)
    with qwen35_grouped_replay():
        y = hybrid_block.checkpointed_forward(
            decoder, hidden_states=x, attention_mask=None, context=None, context_mask=None,
            rotary_pos_emb=None, attention_bias=None, packed_seq_params=packed,
            use_inner_quantization_context=False,
        )
        y.sum().backward()
    torch.testing.assert_close(y, baseline)
    for grad, ref in zip((x.grad, *(p.grad for p in layers.parameters())), reference, strict=True):
        torch.testing.assert_close(grad, ref)
    assert [layer.calls for layer in layers] == [2] * 56 + [1] * 8
    assert len(checkpoint_calls) == 14
