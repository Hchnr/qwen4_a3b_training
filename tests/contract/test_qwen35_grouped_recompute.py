"""Exercise the pinned HybridStack's actual layer loop and its replay boundaries."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.recompute import configure_qwen35_replay_segments, qwen35_grouped_replay


@pytest.mark.parametrize("retain,positions,mixers", [
    (0, (), ()), (4, (), ()), (6, (), ()), (0, (19, 21, 25), ()),
    (32, (), (58, 60)), (32, (), tuple(range(6, 64, 8))), (0, (19, 21, 25), (58,)), (0, (), (60,)),
    # Both a kept mixer followed by a replayed FFN and one followed by a kept FFN.
    (12, (), (0, 60)),
])
def test_grouped_decoder_replay_preserves_forward_and_backward(monkeypatch, retain, positions, mixers):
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
    selected_policy = bool(retain or positions or mixers)
    dtype = torch.bfloat16 if selected_policy else torch.float32
    layers = torch.nn.ModuleList(FFN() if i % 2 else Layer() for i in range(64)).to(dtype)
    if mixers:
        from megatron.bridge.models.qwen.qwen35.modeling.hybrid_model import qwen35_vl_hybrid_stack_spec

        # Use the exact mixer classes from the pinned builder. The scalar synthetic
        # layer above exercises the native checkpoint schedule and BF16 autograd.
        spec = qwen35_vl_hybrid_stack_spec().submodules
        for i in range(0, 64, 2):
            layer_spec = spec.attention_layer if i % 8 == 6 else spec.gdn_layer
            mixer_type = layer_spec.submodules.self_attention.module
            mixer = mixer_type.__new__(mixer_type)
            torch.nn.Module.__init__(mixer)
            layers[i].self_attention = mixer
    native_config = SimpleNamespace(
        recompute_method="uniform", recompute_num_layers=1 if selected_policy else 4, fp8=None, fp4=None,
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
    configure_qwen35_replay_segments([model], retain_mlps=retain, retain_positions=positions, retain_mixers=mixers,
                                    recompute_swiglu=bool(retain or positions), prefix=None if selected_policy else 56)
    if retain == 32:
        # Same native loop boundaries as the all-FFN paired baseline.
        assert len(decoder._qwen35_replay_segments) == 32
        assert all(len(segment.layers) == 2 for segment in decoder._qwen35_replay_segments)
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
    if selected_policy:
        live_ffns = set(positions or range(65 - 2 * retain, 64, 2))
        assert selected_for_swiglu == [layers[i] for i in sorted(live_ffns)]
        selected = live_ffns.union(mixers)
        expected = [1 if i in selected else 2 for i in range(64)]
        assert [layer.calls for layer in layers] == expected
        assert len(checkpoint_calls) == 64 - len(selected)
        if mixers:
            layers[6].self_attention = layers[0].self_attention
            with pytest.raises(ValueError, match="Expected Qwen3VLSelfAttention at Qwen3.5 decoder position 6"):
                configure_qwen35_replay_segments([model], retain_mlps=retain, retain_positions=positions, retain_mixers=mixers)
        layers[1] = Layer()
        with pytest.raises(ValueError, match="Unexpected Qwen3.5 MLPLayer positions"):
            configure_qwen35_replay_segments([model], retain_mlps=retain, retain_positions=positions, retain_mixers=mixers)
    else:
        assert [layer.calls for layer in layers] == [2] * 56 + [1] * 8
        assert len(checkpoint_calls) == 14


@pytest.mark.parametrize("suffix,marker", [("gdn2", "G"), ("attn8", "*")])
def test_retained_mixers_match_actual_9b_recipe_builder(suffix, marker, tmp_path):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    recipe_file = f"configs/run/qwen35_bf16_16k_g32_keep32_swiglu_{suffix}.toml"
    cfg = load_run_settings(Path(__file__).resolve().parents[2] / recipe_file)
    if not Path(cfg.model.hf_path).is_dir():
        pytest.skip("requires the pinned Qwen3.5 checkpoint config")
    model = build_recipe(cfg, tmp_path, init=None).model
    assert model.hybrid_layer_pattern == "G-G-G-*-" * 8
    matching = tuple(i for i, symbol in enumerate(model.hybrid_layer_pattern) if symbol == marker)
    selected = matching[-2:] if marker == "G" else matching
    assert selected == cfg.train.decoder_retain_mixer_positions
    hook, = (h for h in model.pre_wrap_hooks if getattr(h, "func", None) is configure_qwen35_replay_segments)
    assert hook.keywords["retain_mixers"] == selected and hook.keywords["retain_mlps"] == 32
    assert hook.keywords["recompute_swiglu"]
    spec = model.hybrid_stack_spec().submodules
    assert spec.gdn_layer.submodules.self_attention.module is GatedDeltaNet
    assert spec.attention_layer.submodules.self_attention.module is Qwen3VLSelfAttention
