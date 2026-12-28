"""Exact projections, packed offsets, storage lifetime and gradients for selective GDN replay."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.megatron.gdn_core_recompute import _atomic_mixer, _forward, configure_gdn_core_recompute

CONFIGS = Path(__file__).resolve().parents[2] / "configs/run"
RECIPE = CONFIGS / "qwen35_bf16_16128_g32_balance_ffn_norm_gdn_core6.toml"
POSITIONS = (2, 4, 18, 20, 26, 28)


def test_only_six_checkpoint_boundaries_change():
    from qwen_sft.config import load_run_settings

    base = load_run_settings(CONFIGS / "qwen35_bf16_16128_g32_balance_ffn_norm.toml")
    candidate = load_run_settings(RECIPE)
    assert candidate == replace(base, train=replace(base.train, gdn_core_recompute_positions=POSITIONS))
    assert "gdn_core_recompute_positions" not in base.snapshot_dict()["train"]
    for updates in (
        {"gdn_core_recompute_positions": (6,)},
        {"gdn_core_recompute_positions": (2, 2)},
        {"decoder_retain_mixer_positions": (4,)},
        {"gdn_input_replay_positions": (4,)},
        {"fla_grouped_value_heads": False},
        {"decoder_retain_mlp_layers": 24},
    ):
        with pytest.raises(ValueError, match="gdn_core_recompute_positions"):
            replace(candidate, train=replace(candidate.train, **updates)).validate()


@pytest.fixture
def cpu_group(tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "cpu-pg").as_uri(), world_size=1, rank=0)
    try:
        yield
    finally:
        dist.destroy_process_group()


def build_spec(tmp_path, device):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    config = load_run_settings(RECIPE)
    if not Path(config.model.hf_path).is_dir():
        pytest.skip("requires the pinned 9B model config")
    model = build_recipe(config, tmp_path, init=None).model
    cfg = model.transformer
    cfg.init_model_with_meta_device = device == "meta"
    cfg.perform_initialization = False
    cfg.use_cpu_initialization = False
    cfg.global_cp_layout = "contiguous"
    cfg.init_method = cfg.output_layer_init_method = torch.nn.init.zeros_
    cfg.params_dtype = torch.bfloat16
    cfg.gradient_accumulation_fusion = False
    pg = ProcessGroupCollection(tp=dist.group.WORLD, cp=dist.group.WORLD, pp=dist.group.WORLD)
    return model, cfg, pg


def test_real_prewrap_and_native_segment_schedule(cpu_group, tmp_path):
    from megatron.core.transformer.spec_utils import build_module
    from qwen_sft.megatron.ffn_norm_replay import _projection
    from qwen_sft.megatron.recompute import configure_qwen35_replay_segments

    model, cfg, pg = build_spec(tmp_path, "meta")
    spec = model.hybrid_stack_spec().submodules
    spec.attention_layer.params["rotary_dim"] = int(model.kv_channels * model.rotary_percent)
    with (
        patch.object(torch.cuda, "is_available", lambda: True),
        patch.object(torch.cuda, "current_device", lambda: torch.device("meta")),
        patch.object(torch.cuda, "get_device_capability", lambda *args: (9, 0)),
    ):
        stack = {"G": spec.gdn_layer, "*": spec.attention_layer, "-": spec.mlp_layer}
        layers = nn.ModuleList(
            build_module(stack[c], config=cfg, layer_number=i + 1, pg_collection=pg)
            for i, c in enumerate(model.hybrid_layer_pattern)
        )
    decoder = SimpleNamespace(layers=layers, config=cfg, num_layers_per_pipeline_rank=64, pg_collection=pg)
    members = [SimpleNamespace(language_model=SimpleNamespace(decoder=decoder))]
    hooks = {h.func: h for h in model.pre_wrap_hooks if isinstance(h, partial)}
    hooks[configure_qwen35_replay_segments](members)
    hooks[configure_gdn_core_recompute](members)
    assert len(decoder._qwen35_replay_segments) == 32
    for pos in range(0, 64, 2):
        segment = decoder._qwen35_replay_segments[pos // 2]
        assert segment.config.recompute_method == "block"
        assert segment.config.recompute_num_layers == int(pos not in POSITIONS)
        mixer = layers[pos].self_attention
        assert (getattr(mixer.forward, "func", None) is _forward) == (pos in POSITIONS)
        if pos % 8 != 6:
            assert (getattr(mixer.in_proj.forward, "func", None) is _projection) == (pos in POSITIONS)
        if pos in POSITIONS:
            assert mixer.supports_two_stage_attention is _atomic_mixer


def packed(offsets, device):
    from megatron.core.packed_seq_params import PackedSeqParams

    cu = torch.tensor(offsets, dtype=torch.int32, device=device)
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=max(b - a for a, b in zip(offsets, offsets[1:])),
        max_seqlen_kv=max(b - a for a, b in zip(offsets, offsets[1:])),
    )


class _ResidualLayer(nn.Module):
    # In the native recipe the FSDP unit is TransformerLayer, whose output is
    # the mixer's bias-dropout-add. Sharding the inner GDN changes hook order.
    def __init__(self, mixer):
        super().__init__()
        self.self_attention = mixer

    def forward(self, x, **kwargs):
        from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

        y = self.self_attention(x, **kwargs)
        return get_bias_dropout_add(self.training, False)(y, x, 0.0), None


def check_pair(layer, device, widths, *, gemm_log=None):
    from qwen_sft.megatron.ffn_norm_replay import configure_projection_norm_replay

    mixer = layer.self_attention
    # Keep the same sharded weights, two distinct shapes and two live checkpoint
    # contexts. Check all parameter gradients after the reverse-order backprop.
    torch.manual_seed(931)
    counts = {"in": 0, "out": 0, "core": 0}
    saved = []

    def before_input(*args):
        counts["in"] += 1

    def before_output(module, args):
        counts["out"] += 1
        (tensor,) = args
        saved.append((tensor.detach(), tensor.detach().clone()))

    mixer.in_proj.register_forward_pre_hook(before_input)
    mixer.out_proj.register_forward_pre_hook(before_output)
    recurrence = mixer.gated_delta_rule

    def counted(**kwargs):
        counts["core"] += 1
        return recurrence(**kwargs)

    mixer.gated_delta_rule = counted
    fully_shard(layer, mesh=init_device_mesh(device, (1,)))
    hidden = [
        torch.randn(n, 1, widths, device=device, dtype=torch.bfloat16).requires_grad_() for n in (128, 192)
    ]
    metadata = [packed(c, device) for c in ((0, 25, 66, 128), (0, 69, 120, 141, 192))]
    douts = [torch.randn_like(x) for x in hidden]

    def run(replay):
        saved.clear()
        layer.zero_grad(set_to_none=True)
        for x in hidden:
            x.grad = None
        output = [
            layer(x, attention_mask=None, packed_seq_params=pack)[0]
            for x, pack in zip(hidden, metadata, strict=True)
        ]
        assert len(saved) == 2
        before = tuple(t.untyped_storage().nbytes() for t, _ in saved)
        if replay:
            assert before == (0, 0)
        else:
            assert all(before)
        for i in (1, 0):
            output[i].backward(douts[i])
            torch.testing.assert_close(saved[i][0], saved[i][1], atol=0, rtol=0)
        return (
            [y.detach().clone() for y in output],
            [x.grad.clone() for x in hidden],
            {n: p.grad.to_local().clone() for n, p in layer.named_parameters()},
        )

    expected = run(False)
    assert counts == {"in": 2, "out": 2, "core": 2}
    baseline_gemms = sorted(gemm_log or [])
    if gemm_log is not None:
        gemm_log.clear()
    for key in counts:
        counts[key] = 0
    if gemm_log is not None:
        configure_projection_norm_replay(mixer.in_proj)
    mixer.forward = partial(_forward, mixer)
    actual = run(True)
    assert counts == {"in": 2, "out": 2, "core": 4}
    if gemm_log is not None:
        assert sorted(gemm_log) == baseline_gemms
        for projection in ("input", "output"):
            assert gemm_log.count((projection, "TN")) == 2
            assert gemm_log.count((projection, "NN")) == gemm_log.count((projection, "NT")) == 2
    for left, right in zip(actual[:2], expected[:2], strict=True):
        for got, ref in zip(left, right, strict=True):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
    assert actual[2].keys() == expected[2].keys()
    for name, grad in actual[2].items():
        torch.testing.assert_close(grad, expected[2][name], atol=0, rtol=0, msg=lambda m: f"{name}: {m}")


def test_native_core_and_fsdp_cpu(cpu_group, monkeypatch):
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.tensor_parallel import random

    monkeypatch.setattr(random, "_get_recompute_rng_states", lambda: (None, ()))
    monkeypatch.setattr(random, "_replay_rng_states", lambda *_: nullcontext())

    class Projection(nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    class CPUCore(GatedDeltaNet):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(
                linear_cp_mode="headwise", deterministic_mode=False, gdn_gated_output_norm_fusion=False
            )
            self.pg_collection = SimpleNamespace(cp=dist.group.WORLD)
            self.in_proj_dim = 32
            self.in_proj_split_sections = (8, 8, 8, 8)
            self.in_proj = Projection(8, 32, bias=False)
            self.out_proj = Projection(8, 8, bias=False)
            self.out_norm = nn.RMSNorm(8)
            self.gate_weight = nn.Parameter(torch.ones(8))
            self.sp_size = 1
            self.recompute_gdn = self.recompute_norm_out = self.gdn_pre_gated_delta_rule_fusion = False
            self.act_fn = torch.nn.functional.silu
            self.gated_delta_rule = self.recurrence

        def pre_gated_delta_rule(self, x, batch, seq, cp_size, pg, cu, ctx):
            q, k, v, z = x.transpose(0, 1).chunk(4, dim=-1)
            return q, k, v, z, q.mean(-1), k.mean(-1)

        def recurrence(self, *, q, k, v, cu_seqlens, **kwargs):
            # Each document resets, including distinct boundaries in the second
            # still-live pack; all regions share this trainable parameter.
            offsets = cu_seqlens.tolist()
            parts = [
                (q[:, a:b] * k[:, a:b] * self.gate_weight).cumsum(1) + v[:, a:b]
                for a, b in zip(offsets, offsets[1:])
            ]
            return torch.cat(parts, 1), None

    check_pair(_ResidualLayer(CPUCore().to(torch.bfloat16)), "cpu", 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native BF16 TE / FLA / NCCL")
def test_cuda_native_gdn_projections_and_all_sharded_gradients(tmp_path, monkeypatch):
    from megatron.core.transformer.spec_utils import build_module
    from transformer_engine.pytorch.module import layernorm_linear, linear
    from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs
    from qwen_sft.megatron.ffn_norm_replay import ffn_norm_replay
    from megatron.core.ssm.gated_delta_net.common import l2norm
    from megatron.core.jit import jit_fuser

    dist.init_process_group("nccl", init_method=(tmp_path / "cuda-pg").as_uri(), rank=0, world_size=1)
    try:
        model, cfg, pg = build_spec(tmp_path, "cuda")
        spec = model.hybrid_stack_spec().submodules.gdn_layer
        layer = build_module(spec, config=cfg, layer_number=3, pg_collection=pg)
        native = layer.self_attention
        native._prepare_input_for_gated_delta_rule = partial(
            jit_fuser(_prepare_grouped_inputs), native, l2norm
        )
        # Short token axes control memory. Real 4096/12352 channels, trainable
        # convolution/gates/norm, THD segment resets and GVA remain in use.
        torch.manual_seed(1931)
        with torch.no_grad():
            for name, param in native.named_parameters():
                if "norm" in name and param.ndim == 1:
                    param.fill_(1)
                else:
                    param.normal_(0, 0.02)
        calls = []

        def counted(label, native_gemm, *args, **kwargs):
            calls.append((label, kwargs.get("layout", "TN")))
            return native_gemm(*args, **kwargs)

        for label, mod in (("input", layernorm_linear), ("output", linear)):
            monkeypatch.setattr(mod, "general_gemm", partial(counted, label, mod.general_gemm))
        with ffn_norm_replay():
            check_pair(layer, "cuda", 4096, gemm_log=calls)
    finally:
        dist.destroy_process_group()
