"""Exact projections, packed offsets, storage lifetime and gradients for selective GDN replay."""

import os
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
from qwen_sft.megatron.gdn_flashqla import FlashQLAGatedDeltaNetAttention, enable_gdn_flashqla

CONFIGS = Path(__file__).resolve().parents[2] / "configs/run"
RECIPE = CONFIGS / "qwen35_bf16_16128_g32_balance_ffn_norm_gdn_core6.toml"
POSITIONS = (2, 4, 18, 20, 26, 28)
TE_RECIPE = CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core18_te_gdn.toml"
TE_POSITIONS = tuple(i for i in range(0, 48, 2) if i % 8 != 6)
FLASHQLA_RECIPE = CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_flashqla_validate24.toml"
CORE24_POSITIONS = tuple(i for i in range(0, 64, 2) if i % 8 != 6)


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
        {"decoder_retain_mlp_layers": 12},
    ):
        with pytest.raises(ValueError, match="gdn_core_recompute_positions"):
            replace(candidate, train=replace(candidate.train, **updates)).validate()


def test_core18_te_changes_only_the_recurrence_backend():
    from qwen_sft.config import load_run_settings

    base = load_run_settings(CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core18.toml")
    candidate = load_run_settings(TE_RECIPE)
    assert candidate == replace(base, train=replace(
        base.train, fla_grouped_value_heads=False, gdn_kernel_backend="transformer_engine"
    ))
    assert candidate.train.gdn_core_recompute_positions == TE_POSITIONS
    assert candidate.train.train_iters == 8
    for updates in ({"fused_gdn_input": True}, {"gdn_kernel_backend": "torch"}):
        with pytest.raises(ValueError, match="gdn_core_recompute_positions"):
            replace(candidate, train=replace(candidate.train, **updates)).validate()


@pytest.fixture
def cpu_group(tmp_path):
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group("gloo")
    else:
        dist.init_process_group("gloo", init_method=(tmp_path / "cpu-pg").as_uri(), world_size=1, rank=0)
    try:
        groups = [dist.new_group([rank]) for rank in range(dist.get_world_size())]
        yield groups[dist.get_rank()]
    finally:
        dist.destroy_process_group()


def build_spec(tmp_path, device, *, recipe, model_group):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    config = load_run_settings(recipe)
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
    pg = ProcessGroupCollection(tp=model_group, cp=model_group, pp=model_group)
    return model, cfg, pg


@pytest.mark.parametrize(
    ("recipe", "positions"), [(RECIPE, POSITIONS), (TE_RECIPE, TE_POSITIONS), (FLASHQLA_RECIPE, CORE24_POSITIONS)],
    ids=["fla", "te", "flashqla"],
)
def test_real_prewrap_and_native_segment_schedule(cpu_group, tmp_path, recipe, positions):
    from megatron.core.extensions.transformer_engine import TEGatedDeltaNetAttention
    from megatron.core.transformer.spec_utils import build_module
    from qwen_sft.megatron.ffn_norm_replay import _projection
    from qwen_sft.megatron.recompute import configure_qwen35_replay_segments

    model, cfg, pg = build_spec(tmp_path, "meta", recipe=recipe, model_group=cpu_group)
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
    decoder = nn.Module()
    decoder.layers = layers
    decoder.config = cfg
    decoder.num_layers_per_pipeline_rank = 64
    decoder.pg_collection = pg
    language_model = nn.Module()
    language_model.decoder = decoder
    members = [SimpleNamespace(language_model=language_model)]
    hooks = {h.func: h for h in model.pre_wrap_hooks if isinstance(h, partial)}
    hooks[configure_qwen35_replay_segments](members)
    hooks[configure_gdn_core_recompute](members)
    if recipe == FLASHQLA_RECIPE:
        assert model.pre_wrap_hooks.index(hooks[configure_gdn_core_recompute]) < model.pre_wrap_hooks.index(enable_gdn_flashqla)
        enable_gdn_flashqla(members)
    assert len(decoder._qwen35_replay_segments) == 32
    for pos in range(0, 64, 2):
        segment = decoder._qwen35_replay_segments[pos // 2]
        assert segment.config.recompute_method == "block"
        assert segment.config.recompute_num_layers == int(pos not in positions)
        mixer = layers[pos].self_attention
        assert (getattr(mixer.forward, "func", None) is _forward) == (pos in positions)
        if pos % 8 != 6:
            assert (getattr(mixer.in_proj.forward, "func", None) is _projection) == (pos in positions)
        if pos in positions:
            assert mixer.supports_two_stage_attention is _atomic_mixer
            if recipe != RECIPE:
                core_type = FlashQLAGatedDeltaNetAttention if recipe == FLASHQLA_RECIPE else TEGatedDeltaNetAttention
                assert type(mixer.gated_delta_rule) is core_type
                assert mixer.core_attention is mixer.gated_delta_rule
                assert not tuple(mixer.gated_delta_rule.parameters())
                if recipe == TE_RECIPE:
                    assert mixer.gated_delta_rule.num_attention_heads == 32
                assert not mixer.gdn_pre_gated_delta_rule_fusion


def packed(offsets, device):
    from megatron.core.packed_seq_params import PackedSeqParams

    cu = torch.tensor(offsets, dtype=torch.int32, device=device)
    return PackedSeqParams(
        qkv_format="thd",
        total_tokens=offsets[-1],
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
    torch.manual_seed(931 + dist.get_rank())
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

    offsets_seen = []

    def record_core(kwargs):
        counts["core"] += 1
        offsets_seen.append(tuple(kwargs["cu_seqlens"].tolist()))

    if isinstance(recurrence, nn.Module):
        def before_te(module, args, kwargs):
            record_core(kwargs)
            assert kwargs["q"].shape == kwargs["k"].shape
            assert kwargs["q"].shape[:2] == kwargs["v"].shape[:2]
            heads = 16 if isinstance(recurrence, FlashQLAGatedDeltaNetAttention) else 32
            assert kwargs["q"].shape[-2:] == (heads, 128)
            assert kwargs["v"].shape[-2:] == (32, 128)
            assert kwargs["q"].dtype == torch.bfloat16

        recurrence.register_forward_pre_hook(before_te, with_kwargs=True)
    else:
        def counted(**kwargs):
            record_core(kwargs)
            return recurrence(**kwargs)

        mixer.gated_delta_rule = counted

    fully_shard(layer, mesh=init_device_mesh(device, (dist.get_world_size(),)))
    hidden = [
        torch.randn(n, 1, widths, device=device, dtype=torch.bfloat16).requires_grad_() for n in (128, 192)
    ]
    offsets = [(0, 25, 66, 128), (0, 69, 120, 141, 192)]
    metadata = [packed(c, device) for c in offsets]
    douts = [torch.zeros_like(x) for x in hidden]
    for dy, (_, start, end, *_) in zip(douts, offsets, strict=True):
        dy[start:end].normal_()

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
            assert output[i].dtype == torch.bfloat16
            output[i].backward(douts[i])
            start, end = offsets[i][1:3]
            dx = hidden[i].grad
            assert dx[:start].count_nonzero() == dx[end:].count_nonzero() == 0
            assert dx[start:end].count_nonzero() > 0
            torch.testing.assert_close(saved[i][0], saved[i][1], atol=0, rtol=0)
        return (
            [y.detach().clone() for y in output],
            [x.grad.clone() for x in hidden],
            {n: p.grad.to_local().clone() for n, p in layer.named_parameters()},
        )

    expected = run(False)
    assert counts == {"in": 2, "out": 2, "core": 2}
    assert offsets_seen == offsets
    offsets_seen.clear()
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
    assert offsets_seen == offsets + offsets[::-1]
    if gemm_log is not None:
        assert sorted(gemm_log) == baseline_gemms
        for projection in ("input", "output"):
            assert gemm_log.count((projection, "TN")) == 2
            assert gemm_log.count((projection, "NN")) == gemm_log.count((projection, "NT")) == 2
    for left, right in zip(actual[:2], expected[:2], strict=True):
        for got, ref in zip(left, right, strict=True):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
    assert actual[2].keys() == expected[2].keys()
    if dist.get_world_size() > 1:
        for param in layer.parameters():
            assert param.grad.placements[0].is_shard(0)
            assert param.grad.to_local().numel() < param.grad.numel()
    for name, grad in actual[2].items():
        torch.testing.assert_close(grad, expected[2][name], atol=0, rtol=0, msg=lambda m: f"{name}: {m}")

    # Change the preceding and following samples, then repeat the selected
    # native checkpoint with the same middle sample, boundaries and upstream grad.
    modified = hidden[0].detach().clone()
    start, end = offsets[0][1:3]
    modified[:start].neg_()
    modified[end:].neg_()
    modified.requires_grad_()
    y = layer(modified, attention_mask=None, packed_seq_params=metadata[0])[0]
    torch.testing.assert_close(y[start:end], actual[0][0][start:end], atol=0, rtol=0)
    y.backward(douts[0])
    torch.testing.assert_close(modified.grad, actual[1][0], atol=0, rtol=0)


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
            self.pg_collection = SimpleNamespace(cp=cpu_group)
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


@pytest.mark.parametrize("recipe", [RECIPE, TE_RECIPE, FLASHQLA_RECIPE], ids=["fla", "te", "flashqla"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native BF16 TE / FLA / NCCL")
def test_cuda_native_gdn_projections_and_all_sharded_gradients(tmp_path, monkeypatch, recipe):
    from megatron.core.transformer.spec_utils import build_module
    from transformer_engine.pytorch.module import layernorm_linear, linear
    from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs
    from qwen_sft.megatron.ffn_norm_replay import ffn_norm_replay
    from megatron.core.ssm.gated_delta_net.common import l2norm
    from megatron.core.jit import jit_fuser

    if recipe == FLASHQLA_RECIPE:
        pytest.importorskip("flash_qla")
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    else:
        dist.init_process_group("nccl", init_method=(tmp_path / "cuda-pg").as_uri(), rank=0, world_size=1)
    try:
        # torchrun exercises actual reduce-scatter over DP; TP=PP=CP remain one.
        groups = [dist.new_group([rank]) for rank in range(dist.get_world_size())]
        model, cfg, pg = build_spec(tmp_path, "cuda", recipe=recipe, model_group=groups[dist.get_rank()])
        spec = model.hybrid_stack_spec().submodules.gdn_layer
        layer = build_module(spec, config=cfg, layer_number=3, pg_collection=pg)
        native = layer.self_attention
        if recipe != TE_RECIPE:
            native._prepare_input_for_gated_delta_rule = partial(
                jit_fuser(_prepare_grouped_inputs), native, l2norm
            )
        if recipe == FLASHQLA_RECIPE:
            native.core_attention = native.gated_delta_rule = FlashQLAGatedDeltaNetAttention()
        elif recipe == TE_RECIPE:
            from megatron.core.extensions.transformer_engine import TEGatedDeltaNetAttention

            assert type(native.gated_delta_rule) is TEGatedDeltaNetAttention
        # Short token axes control memory. Real 4096/12352 channels, trainable
        # convolution/gates/norm and the selected native THD recurrence remain in use.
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native BF16 fused GDN output norm")
def test_cuda_flashqla_strided_gate_and_native_fused_norm():
    from megatron.core.fusions.fused_gated_norm import fused_gated_norm
    from megatron.core.jit import jit_fuser
    from megatron.core.ssm.gated_delta_net.common import l2norm
    from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs

    tokens = 16_128
    generator = torch.Generator(device="cuda").manual_seed(159)

    def randn(*shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)

    projected = randn(1, tokens, 12_352)
    conv = randn(1, tokens, 8192)
    recurrence = randn(1, tokens, 32, 128)
    weight = randn(128).mul_(0.01)
    dy = torch.zeros_like(recurrence)
    dy[:, 4096:8192].normal_(generator=generator)
    scales = torch.zeros(32, device="cuda", dtype=torch.float32)

    def compute_gates(log_scale, bias, _batch, _seq_len, beta, alpha):
        decay = -log_scale.exp() * torch.nn.functional.softplus(alpha.float() + bias)
        return decay, {"beta": beta.float().sigmoid()}

    mixer = SimpleNamespace(num_key_heads=16, num_value_heads=32, key_head_dim=128, value_head_dim=128,
                            qk_dim_local_tp=2048, v_dim_local_tp=4096, _compute_gates=compute_gates)
    prepare = jit_fuser(_prepare_grouped_inputs)

    def run(strided_gate):
        projection = projected.detach().requires_grad_()
        x = recurrence.detach().requires_grad_()
        w = weight.detach().requires_grad_()
        _, z, beta, alpha = projection.split((8192, 4096, 32, 32), dim=-1)
        gate = prepare(mixer, l2norm, conv, z.view(1, tokens, 32, 128), scales, scales,
                       1, tokens, beta, alpha, strided_gate=strided_gate)["gate"]
        assert torch._C._is_alias_of(gate, projection) == strided_gate
        assert gate.stride(1) == (12_352 if strided_gate else 4096)
        output = fused_gated_norm(x, gate, w, 1e-6, True)
        grads = torch.autograd.grad(output, (x, projection, w), grad_outputs=dy)
        return (output.detach(), *grads)

    expected = run(False)
    actual = run(True)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
