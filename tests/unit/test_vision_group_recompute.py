"""CPU contracts for opt-in vision grouping, not GPU equivalence or performance."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.config import load_run_settings


RUN_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "run"
STEM = "qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8"


def test_group3_recipe_is_opt_in_and_preserves_existing_fingerprint():
    base = load_run_settings(RUN_CONFIGS / f"{STEM}_validate24.toml")
    grouped = load_run_settings(RUN_CONFIGS / f"{STEM}_vgroup3_validate24.toml")
    assert base.train.vision_recompute_group_size is None
    assert "vision_recompute_group_size" not in base.snapshot_dict()["train"]
    assert base.fingerprint == "133bac668f353bcfd45f2000847d17d34d2fbb5d35f9d7bf1fa520fc830f98e4"
    assert grouped == replace(base, train=replace(base.train, vision_recompute_group_size=3))
    assert grouped.snapshot_dict()["train"]["vision_recompute_group_size"] == 3
    assert grouped.fingerprint != base.fingerprint
    assert grouped.ordinary_dp_size(8) == 8 and grouped.gradient_accumulation(8) == 4


@pytest.mark.parametrize("size", [1, 3, 9, 27])
def test_only_equal_complete_vision_groups_are_accepted(size):
    base = load_run_settings(RUN_CONFIGS / f"{STEM}_validate24.toml")
    replace(base, train=replace(base.train, vision_recompute_group_size=size)).validate()


@pytest.mark.parametrize("size", [0, 2, 4, 8, 10, 26, 28, True, 3.0, "3"])
def test_partial_noninteger_or_oversized_group_fails(size):
    base = load_run_settings(RUN_CONFIGS / f"{STEM}_validate24.toml")
    with pytest.raises(ValueError, match="vision_recompute_group_size"):
        replace(base, train=replace(base.train, vision_recompute_group_size=size)).validate()


def test_group_rejects_incompatible_scope():
    grouped = load_run_settings(RUN_CONFIGS / f"{STEM}_vgroup3_validate24.toml")
    invalid = [
        replace(grouped, train=replace(grouped.train, vision_recompute_layers=n)) for n in (0, 25, 27)
    ] + [
        replace(grouped, train=replace(grouped.train, activation_recompute=False)),
        replace(grouped, train=replace(grouped.train, torch_fsdp2_vision_stack=False)),
        replace(grouped, train=replace(grouped.train, torch_fsdp2_accumulate_vision_layers=False)),
        replace(grouped, train=replace(grouped.train, global_batch_size=24)),
        replace(grouped, train=replace(grouped.train, optimizer_cpu_offload=True)),
        replace(grouped, train=replace(grouped.train, vision_layer_cudagraphs=True)),
        replace(grouped, train=replace(grouped.train, compile_vlm=True)),
        replace(grouped, train=replace(grouped.train, precision="fp16")),
        replace(grouped, train=replace(grouped.train, fp8="e4m3")),
        replace(grouped, data=replace(grouped.data, balance_fixed_packs=False)),
        replace(grouped, sft=replace(grouped.sft, packing=False)),
        replace(grouped, sft=replace(grouped.sft, fixed_length_padding=False)),
        replace(grouped, model=replace(grouped.model, text_only=True)),
        replace(grouped, model=replace(grouped.model, trainable="last_block")),
        replace(grouped, parallel=replace(grouped.parallel, cp=2)),
        replace(grouped, parallel=replace(grouped.parallel, torch_fsdp2=False)),
    ]
    for settings in invalid:
        with pytest.raises(ValueError):
            settings.validate()


def _architecture_model(depth):
    builder = type("Qwen35VLModelBuilder", (), {})
    return SimpleNamespace(
        vision_config=SimpleNamespace(depth=depth), vocab_size=248_320, pre_wrap_hooks=[],
        hybrid_layer_pattern="G-G-G-*-", get_builder_cls=lambda: builder,
        transformer=SimpleNamespace(mrope_section=[11, 11, 10], num_moe_experts=None, num_layers=64,
                                    hidden_size=4096, num_attention_heads=16, num_query_groups=4, mtp_num_layers=1),
    )


def test_architecture_preserves_language_policy_and_checks_actual_depth():
    from qwen_sft.megatron.recipe import _configure_architecture

    grouped = load_run_settings(RUN_CONFIGS / f"{STEM}_vgroup3_validate24.toml")
    # Keep this isolated CPU check independent of optional Megatron/FlashQLA imports;
    # config validation above exercises the full production recipe unchanged.
    simple = replace(grouped,
        data=replace(grouped.data, host_vision_grid=False),
        train=replace(grouped.train, decoder_retain_mlp_layers=0, decoder_retain_mlp_positions=(),
                      decoder_retain_mixer_positions=(), gdn_core_recompute_positions=(),
                      attention_core_recompute_positions=(), masked_head_chunk_rows=0,
                      gdn_flashqla=False, packed_gdn_metadata=False, fused_language_absolute_rope=False))
    model = _architecture_model(27)
    _configure_architecture(model, simple)
    assert (model.vision_recompute_granularity, model.vision_recompute_method,
            model.vision_recompute_num_layers) == ("full", "uniform", 3)
    assert (model.transformer.recompute_granularity, model.transformer.recompute_method,
            model.transformer.recompute_num_layers) == ("full", "uniform", 1)
    with pytest.raises(ValueError, match="exactly 27"):
        _configure_architecture(_architecture_model(28), simple)
    with_deepstack = _architecture_model(27)
    with_deepstack.vision_config.deepstack_visual_indexes = [3]
    with pytest.raises(ValueError, match="empty deepstack"):
        _configure_architecture(with_deepstack, simple)


def test_runtime_guard_checks_constructed_stack_and_actual_dp_ga(monkeypatch):
    import torch.distributed as dist
    from qwen_sft.megatron.vision_group_recompute import validate_vision_recompute_group

    megatron = ModuleType("megatron")
    core = ModuleType("megatron.core")
    calculator = ModuleType("megatron.core.num_microbatches_calculator")
    calculator.get_num_microbatches = lambda: 4
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.num_microbatches_calculator", calculator)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    cfg = SimpleNamespace(num_layers=27, pipeline_model_parallel_size=1, recompute_granularity="full",
                          recompute_method="uniform", recompute_num_layers=3, fp8=None, cuda_graph_impl="none")
    decoder = SimpleNamespace(layers=[object() for _ in range(27)], num_layers_per_pipeline_rank=27,
                              config=cfg, deepstack_visual_indexes=[], deepstack_merger_list=[])
    models = [SimpleNamespace(vision_model=SimpleNamespace(decoder=decoder))]
    assert validate_vision_recompute_group(models, group_size=3) is models
    decoder.layers.pop()
    with pytest.raises(ValueError, match="27 local"):
        validate_vision_recompute_group(models, group_size=3)
    decoder.layers.append(object())
    decoder.deepstack_visual_indexes = [2]
    with pytest.raises(ValueError, match="empty deepstack"):
        validate_vision_recompute_group(models, group_size=3)
    decoder.deepstack_visual_indexes = []
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    with pytest.raises(ValueError, match="actual single-node DP8 and GA4"):
        validate_vision_recompute_group(models, group_size=3)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    calculator.get_num_microbatches = lambda: 3
    with pytest.raises(ValueError, match="actual single-node DP8 and GA4"):
        validate_vision_recompute_group(models, group_size=3)


class _RandomLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x + torch.tanh(self.linear(x)) * torch.rand_like(x)


class _SyncProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.flags, self.reshards = [], []

    def set_requires_gradient_sync(self, enabled, *, recurse):
        assert not recurse
        self.flags.append(enabled)

    def set_reshard_after_backward(self, enabled, *, recurse):
        assert not recurse
        self.reshards.append(enabled)


class _GroupedCPUModel(nn.Module):
    def __init__(self, group):
        super().__init__()
        self.layers = nn.ModuleList(_RandomLayer() for _ in range(27))
        self.group = group

    def forward(self, x):
        for start in range(0, len(self.layers), self.group):
            end = start + self.group
            assert end <= len(self.layers)
            def run(value, a=start, b=end):
                for layer in self.layers[a:b]:
                    value = layer(value)
                return value
            x = checkpoint(run, x, use_reentrant=True, preserve_rng_state=True)
        return x


def _exercise_grouped_cpu(model, seed, monkeypatch):
    """Exercise generic CPU checkpoint ordering and the actual GA4 sync hook.

    This does not emulate TE kernels, CUDA RNG, packed geometry or distributed FSDP.
    """
    core, calculator, megatron = ModuleType("megatron.core"), ModuleType("megatron.core.num_microbatches_calculator"), ModuleType("megatron")
    calculator.get_num_microbatches = lambda: 4
    megatron.core = core
    core.num_microbatches_calculator = calculator
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.num_microbatches_calculator", calculator)
    from qwen_sft.megatron.fsdp import _torch_fsdp2_delay_global_reduce
    sync = _SyncProbe()
    _torch_fsdp2_delay_global_reduce(model, hybrid_shard=False, resident_units=(sync,))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.manual_seed(seed)
    observations = []
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        for mb in range(4):
            x = torch.full((2, 4), 0.1 + 0.01 * step + 0.02 * mb, requires_grad=True)
            out = model(x)
            after_forward = torch.random.get_rng_state().clone()
            (out.square().mean() / 4).backward()
            observations.append((out.detach().clone(), x.grad.clone(), after_forward,
                                 torch.random.get_rng_state().clone()))
        observations.append(tuple(p.grad.clone() for p in model.parameters()))
        optimizer.step()
        observations.append(tuple(p.detach().clone() for p in model.parameters()))
    assert sync.flags == ([False, False, False, True] * 3)
    assert sync.reshards == sync.flags
    assert all(layer.calls == 24 for layer in model.layers)  # 12 forwards + 12 replays
    return observations


def test_generic_cpu_checkpoint_rng_gradients_and_ga4_sync(monkeypatch):
    torch.manual_seed(94)
    native = _GroupedCPUModel(group=1)
    grouped = deepcopy(native)
    grouped.group = 3
    a = _exercise_grouped_cpu(native, 513, monkeypatch)
    b = _exercise_grouped_cpu(grouped, 513, monkeypatch)
    assert len(a) == len(b)
    for left, right in zip(a, b, strict=True):
        for x, y in zip(left, right, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
