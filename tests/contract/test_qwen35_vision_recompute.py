from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from qwen_sft.config import load_run_settings


@pytest.mark.parametrize("count", [18, 19, 21])
def test_bf16_vision_block_replays_only_requested_prefix(monkeypatch, count):
    native = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.transformer_block")

    class Layer(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            self.layer_number = i + 1
            self.scale = torch.nn.Parameter(torch.full((4,), 1.0 + i / 1024, dtype=torch.bfloat16))
            self.calls = 0

        def forward(self, x, **kwargs):
            self.calls += 1
            return x * self.scale, None

    block = native.Qwen3VLVisionTransformerBlock.__new__(native.Qwen3VLVisionTransformerBlock)
    torch.nn.Module.__init__(block)
    block.config = SimpleNamespace(fp8=False, recompute_method="block", recompute_num_layers=count,
                                   distribute_saved_activations=False)
    block.layers = torch.nn.ModuleList([Layer(i) for i in range(27)])
    block.num_layers_per_pipeline_rank = 27
    block.deepstack_visual_indexes = []
    eager = deepcopy(block.layers)

    # Only TP's CUDA RNG checkpoint primitive is replaced. The routing of
    # 27 native layer calls comes from the pinned vision block itself.
    def cpu_checkpoint(fn, distribute, *xs):
        assert not distribute
        return checkpoint(fn, *xs, use_reentrant=True)

    monkeypatch.setattr(native.tensor_parallel, "checkpoint", cpu_checkpoint)
    x = torch.randn(8, 4, dtype=torch.bfloat16, requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    expected = ref
    for layer in eager:
        expected, _ = layer(expected)
    actual, features = block._checkpointed_forward(x, None, None, None, None, None, None, False)
    assert features == [] and torch.equal(actual, expected)
    actual.float().sum().backward()
    expected.float().sum().backward()
    assert [l.calls for l in block.layers] == [2] * count + [1] * (27 - count)
    assert torch.equal(x.grad, ref.grad)
    for a, b in zip(block.layers, eager, strict=True):
        assert a.scale.grad is not None and torch.equal(a.scale.grad, b.scale.grad)


@pytest.mark.parametrize("count", [0, 21])
def test_qwen35_bridge_applies_explicit_vision_policy_and_preserves_decoder(count, tmp_path):
    native = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.transformer_config")
    from qwen_sft.megatron.recipe import build_recipe

    root = Path(__file__).resolve().parents[2]
    settings = load_run_settings(root / f"configs/run/qwen35_bf16_gva_vision_replay{count}.toml")
    if not Path(settings.model.hf_path).is_dir():
        pytest.skip("requires the pinned Qwen3.5 snapshot")
    recipe = build_recipe(settings, tmp_path, init=None)
    vision = native.get_vision_model_config(recipe.model.vision_config, megatron_config=recipe.model)
    assert vision.num_layers == 27
    assert (vision.recompute_granularity, vision.recompute_method, vision.recompute_num_layers) == (
        ("full", "block", count) if count else (None, None, None)
    )
    decoder = recipe.model.transformer
    assert (decoder.recompute_granularity, decoder.recompute_method, decoder.recompute_num_layers) == (
        "full", "uniform", 1,
    )


def test_whole_vision_fsdp_stack_keeps_native_layer_compile_and_recompute(tmp_path):
    tc = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.transformer_config")
    from qwen_sft.megatron.compile import compile_model
    from qwen_sft.megatron.recipe import build_recipe

    configs = Path(__file__).resolve().parents[2] / "configs/run"
    name = "qwen35_bf16_16k_g32_swiglu_balance_grid_resident"
    for suffix in ("", "_stack"):
        settings = load_run_settings(configs / f"{name}{suffix}.toml")
        if not Path(settings.model.hf_path).is_dir():
            pytest.skip("requires the pinned Qwen3.5 snapshot")
        model = build_recipe(settings, tmp_path, init=None).model
        vision = tc.get_vision_model_config(model.vision_config, megatron_config=model)
        assert vision.num_layers == 27
        assert (vision.recompute_granularity, vision.recompute_method, vision.recompute_num_layers) == (
            "full", "uniform", 1,
        )
        compile_hook, = (hook for hook in model.pre_wrap_hooks if getattr(hook, "func", None) is compile_model)
        assert compile_hook.keywords == {"dynamic": False, "vision": True, "vision_units": True, "vlm": False}
