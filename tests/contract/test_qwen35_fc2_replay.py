from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.fc2_replay import _fc2_forward, _scoped_checkpoint


def test_bf16_down_projection_retains_native_forward_and_gradients_across_microbatches():
    torch.manual_seed(31)
    layer = torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    inputs = [torch.randn(8, 1, 16, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
    calls = []

    def project(x):
        calls.append(1)
        return F.linear(x, layer.weight), None

    def block(x):
        out, _ = _fc2_forward(layer, project, x.tanh())
        return out.square()

    baseline = [block(x) for x in inputs]
    sum(out.float().sum() for out in baseline).backward()
    ref_grads = [out.grad.clone() for out in (*inputs, layer.weight)]
    for x in (*inputs, layer.weight):
        x.grad = None
    calls.clear()

    test_checkpoint = partial(checkpoint, use_reentrant=True)
    results = [_scoped_checkpoint(test_checkpoint, block, x) for x in inputs]
    # Replay an older microbatch while the new one is outstanding.
    for result in results:
        result.float().sum().backward()
    assert len(calls) == len(inputs)
    for ref, out in zip(baseline, results, strict=True):
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    for ref, out in zip(ref_grads, (*inputs, layer.weight), strict=True):
        torch.testing.assert_close(out.grad, ref, rtol=0, atol=0)


def test_pinned_te_down_projection_placeholder_is_bias_free(monkeypatch):
    from types import SimpleNamespace
    import pytest

    te = pytest.importorskip("megatron.core.extensions.transformer_engine")
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from qwen_sft.megatron.fc2_replay import configure_fc2_replay

    config = TransformerConfig(
        num_layers=64, hidden_size=4096, num_attention_heads=16, ffn_hidden_size=12288, bf16=True,
        params_dtype=torch.bfloat16, init_model_with_meta_device=True, perform_initialization=False,
    )
    # TE checks CUDA availability even for its metadata-only constructor.
    # Only lift that guard. Every native parameter and empty bias is on meta.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(64))
    model = SimpleNamespace(language_model=SimpleNamespace(decoder=decoder))
    group = ProcessGroupCollection()

    def make_fc2(bias):
        return te.TERowParallelLinear(
            12288, 4096, config=config, init_method=lambda _: None, input_is_parallel=True,
            skip_bias_add=True, bias=bias, is_expert=False, pg_collection=group,
        )

    for position in range(1, 64, 2):
        layer = decoder.layers[position]
        layer.mlp = torch.nn.Module()
        layer.mlp.linear_fc2 = make_fc2(False)
        bias = layer.mlp.linear_fc2.bias
        assert bias.is_meta and bias.numel() == 0 and not bias.requires_grad
    last = decoder.layers[-1].mlp
    good = last.linear_fc2
    last.linear_fc2 = make_fc2(True)
    assert last.linear_fc2.bias.is_meta and last.linear_fc2.bias.requires_grad
    with pytest.raises(ValueError, match=r"bias-free.*layers.63.mlp.linear_fc2"):
        configure_fc2_replay([model])
    last.linear_fc2.bias.requires_grad_(False)
    with pytest.raises(ValueError, match="bias-free"):
        configure_fc2_replay([model])
    last.linear_fc2 = good
    configure_fc2_replay([model])
    assert all(layer.mlp.linear_fc2.forward.func is _fc2_forward for layer in list(decoder.layers)[1::2])
