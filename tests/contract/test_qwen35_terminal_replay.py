"""Test exact native residual values and both affine gradients across mixer checkpoint replay."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.megatron.terminal_replay import _bda, _project, configure_terminal_replay, terminal_checkpoint_replay


def test_candidate_changes_only_terminal_replay(tmp_path):
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    configs = Path(__file__).resolve().parents[2] / "configs/run"
    candidate = load_run_settings(configs / "qwen35_bf16_16k_g32_balance_grid_resident_terminal.toml")
    base = load_run_settings(configs / "qwen35_bf16_16k_g32_swiglu_balance_grid_resident.toml")
    assert candidate == replace(base, train=replace(base.train, reuse_terminal_mixer_output=True))
    if not Path(candidate.model.hf_path).is_dir():
        pytest.skip("requires the original model config")
    model = build_recipe(candidate, tmp_path, init=None).model
    assert configure_terminal_replay in model.pre_wrap_hooks
    assert model.hybrid_layer_pattern == "G-G-G-*-" * 8
    spec = model.hybrid_stack_spec().submodules
    assert spec.gdn_layer.module.__name__ == "Qwen35HybridAttentionLayer"
    assert spec.attention_layer.module.__name__ == "Qwen35VLHybridAttentionLayer"
    for layer_spec, attr in ((spec.gdn_layer, "out_proj"), (spec.attention_layer, "linear_proj")):
        assert layer_spec.submodules.self_attn_bda.__name__ == "get_bias_dropout_add"
        assert layer_spec.submodules.cross_attention.__name__ == layer_spec.submodules.mlp.__name__ == "IdentityOp"
        assert getattr(layer_spec.submodules.self_attention.submodules, attr).__name__ == "TERowParallelLinear"


class _CPUProjection(torch.nn.Module):
    """The pinned BF16 [S,B,H] GEMM contract. Actual TE is exercised by the CUDA test."""
    def __init__(self, h):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(h, h, dtype=torch.bfloat16) / 8)

    def forward(self, x):
        from transformer_engine.pytorch.module import linear

        class Affine(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w):
                ctx.save_for_backward(x, w)
                return linear.general_gemm(w, x, out_dtype=x.dtype)[0]

            @staticmethod
            def backward(ctx, dy):
                x, w = ctx.saved_tensors
                dx = linear.general_gemm(w, dy, grad=True, layout="NN")[0]
                dw = linear.general_gemm(x, dy, grad=True, layout="NT")[0]
                return dx, dw

        return Affine.apply(x, self.weight), None


def cpu_gemm(a, b, *, layout="TN", **kwargs):
    if layout == "TN":
        value = b @ a.T
    elif layout == "NN":
        value = b @ a
    else:
        value = b.flatten(0, -2).T @ a.flatten(0, -2)
    return value, None, None, None


class _MixerLayer(torch.nn.Module):
    def __init__(self, proj, *, altered=""):
        from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
        super().__init__()
        self.self_attention = torch.nn.Module()
        self.self_attention.proj = proj
        self.self_attn_bda = get_bias_dropout_add
        self.altered = altered

    def enable(self):
        proj = self.self_attention.proj
        proj.forward = partial(_project, self, proj, proj.forward)
        self.self_attn_bda = partial(_bda, self, self.self_attn_bda)

    def forward(self, x):
        # Both branches reach x. The nonlinear input and downstream loss make
        # incorrect folded values, dgrad, or linear weight gradients observable.
        projected, bias = self.self_attention.proj(x.tanh())
        if self.altered == "projection":
            projected = projected.square()
        # Same BDA implementation and tuple convention as the true mixer.
        y = self.self_attn_bda(True, False)((projected, bias), x, 0.0)
        if self.altered == "inplace":
            y.square_()
        return y.square() if self.altered == "output" else y


def configure_pg(device, temp_path):
    backend = "gloo" if device == "cpu" else "nccl"
    dist.init_process_group(backend, init_method=(temp_path / "pg").as_uri(), world_size=1, rank=0)


def compare_sharded_checkpoints(device, projection, native_gemm, tmp_path):
    from megatron.core.activation_policy.recompute import recompute
    from transformer_engine.pytorch.module import linear

    torch.manual_seed(197)
    configure_pg(device, tmp_path)
    try:
        layer = _MixerLayer(projection)
        dimension = projection.weight.shape[-1]
        fully_shard(layer, mesh=init_device_mesh(device, (1,)))
        counts = []
        def counted(*args, **kwargs):
            counts.append((kwargs.get("grad", False), kwargs.get("layout", "TN")))
            return native_gemm(*args, **kwargs)

        pair = [torch.randn(n, 1, dimension, device=device, dtype=torch.bfloat16).requires_grad_()
                for n in (128, 192)]
        gradients = [torch.randn_like(x) for x in pair]
        def run():
            layer.zero_grad(set_to_none=True)
            for x in pair:
                x.grad = None
            outputs = [recompute.precision_aware_checkpoint(layer, SimpleNamespace(fp8=None, fp4=None),
                                                           dist.group.WORLD, x) for x in pair]
            for out, dy in zip(reversed(outputs), reversed(gradients), strict=True):
                out.tanh().backward(dy)
            return ([y.detach().clone() for y in outputs], [x.grad.detach().clone() for x in pair],
                    [p.grad.to_local().detach().clone() for p in layer.parameters()])
        with patch.object(linear, "general_gemm", counted):
            expected = run()
            baseline_calls = list(counts)
            counts.clear()
            layer.enable()
            with terminal_checkpoint_replay():
                actual = run()
        assert baseline_calls.count((False, "TN")) == 4 and counts.count((False, "TN")) == 2
        assert [r for r in baseline_calls if r[0]] == [r for r in counts if r[0]]
        assert {r for r in counts if r[0]} == {(True, "NN"), (True, "NT")}
        for outputs, reference in zip(actual, expected, strict=True):
            for output, ref in zip(outputs, reference, strict=True):
                assert torch.isfinite(output).all()
                torch.testing.assert_close(output, ref, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_cpu_fsdp2_and_actual_megatron_checkpoint(monkeypatch, tmp_path):
    from megatron.core.tensor_parallel import random

    # Preserve the native backward, activation replay context and FSDP post-
    # backward. Only the three CUDA RNG accessors need a CPU equivalent.
    monkeypatch.setattr(random, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
    monkeypatch.setattr(random, "_set_all_rng_states", torch.set_rng_state)
    monkeypatch.setattr(random, "_fork_rng", lambda: torch.random.fork_rng(devices=[]))
    compare_sharded_checkpoints("cpu", _CPUProjection(16), cpu_gemm, tmp_path)


@pytest.mark.parametrize("altered", ["projection", "output", "inplace"])
def test_changed_consumer_rejected_on_first_forward(altered):
    from megatron.core.activation_policy.recompute import recompute
    from torch.utils.checkpoint import checkpoint
    from transformer_engine.pytorch.module import linear

    layer = _MixerLayer(_CPUProjection(16), altered=altered)
    layer.enable()
    with (patch.object(recompute, "precision_aware_checkpoint", partial(checkpoint, use_reentrant=True)),
          patch.object(linear, "general_gemm", cpu_gemm), terminal_checkpoint_replay(),
          pytest.raises(RuntimeError, match="residual")):
        x = torch.randn(4, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        recompute.precision_aware_checkpoint(layer, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native BF16 TE and NCCL")
def test_cuda_fsdp2_native_te_megatron_terminal_replay(tmp_path):
    from megatron.core.extensions.transformer_engine import TERowParallelLinear
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from transformer_engine.pytorch.module import linear

    cfg = TransformerConfig(num_layers=64, hidden_size=4096, num_attention_heads=8, bf16=True,
                            params_dtype=torch.bfloat16, gradient_accumulation_fusion=False)
    row = TERowParallelLinear(4096, 4096, config=cfg, init_method=partial(torch.nn.init.normal_, std=0.02),
                              bias=False, input_is_parallel=True, skip_bias_add=True, is_expert=False,
                              pg_collection=ProcessGroupCollection())
    compare_sharded_checkpoints("cuda", row, linear.general_gemm, tmp_path)


def test_real_decoder_construction_and_terminal_consumer(monkeypatch, tmp_path):
    from megatron.core.activation_policy.recompute import recompute
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel import random
    from megatron.core.transformer.spec_utils import build_module
    from transformer_engine.pytorch.module import linear
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    cfg = load_run_settings(Path(__file__).resolve().parents[2] / "configs/run/qwen35_bf16_16k_g32_balance_grid_resident_terminal.toml")
    if not Path(cfg.model.hf_path).is_dir():
        pytest.skip("requires the original model config")
    configure_pg("cpu", tmp_path)
    try:
        provider = build_recipe(cfg, tmp_path, init=None).model
        spec = provider.hybrid_stack_spec().submodules
        spec.attention_layer.params["rotary_dim"] = int(provider.kv_channels * provider.rotary_percent)
        native = provider.transformer
        native.init_model_with_meta_device = True
        native.perform_initialization = False
        native.use_cpu_initialization = False
        native.global_cp_layout = "contiguous"
        native.init_method = native.output_layer_init_method = torch.nn.init.zeros_
        group = ProcessGroupCollection(tp=dist.group.WORLD, cp=dist.group.WORLD, pp=dist.group.WORLD)
        with (patch.object(torch.cuda, "is_available", lambda: True),
              patch.object(torch.cuda, "current_device", lambda: torch.device("meta")),
              patch.object(torch.cuda, "get_device_capability", lambda *args: (9, 0))):
            layers = torch.nn.ModuleList(
                torch.nn.Identity() if i % 2 else build_module(spec.attention_layer if i % 8 == 6 else spec.gdn_layer,
                                                               config=native, layer_number=i+1, pg_collection=group)
                for i in range(64)
            )
        model = SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers)))
        monkeypatch.setattr(random, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
        monkeypatch.setattr(random, "_set_all_rng_states", torch.set_rng_state)
        monkeypatch.setattr(random, "_fork_rng", lambda: torch.random.fork_rng(devices=[]))
        monkeypatch.setattr(linear, "general_gemm", cpu_gemm)
        # Exercise both real TransformerLayer forwards, including cross-attention,
        # identity MLPLayer/BDA, viewless wrapping and the checkpoint output. Only
        # the large mixer prefix and TE CUDA math are substituted for CPU ops.
        targets = []
        for pos, attr in ((0, "out_proj"), (6, "linear_proj")):
            layer = layers[pos]
            proj = getattr(layer.self_attention, attr)
            small = _CPUProjection(16)
            monkeypatch.setattr(proj, "_te_forward", lambda x, small=small: small(x)[0])
            monkeypatch.setattr(layer.self_attention, "forward",
                                lambda hidden_states, *args, proj=proj, **kwargs: proj(hidden_states.tanh()))
            targets.append((layer, small, torch.randn(4, 1, 16, dtype=torch.bfloat16).requires_grad_()))
        def evaluate(layer, small, x):
            x.grad = small.weight.grad = None
            y = recompute.precision_aware_checkpoint(lambda inp: layer(inp, attention_mask=None)[0],
                                                     native, dist.group.WORLD, x)
            y.tanh().sum().backward()
            return y.detach().clone(), x.grad.clone(), small.weight.grad.clone()
        expected = [evaluate(*target) for target in targets]
        configure_terminal_replay([model])
        with terminal_checkpoint_replay():
            actual = [evaluate(*target) for target in targets]
        for left, right in zip(actual, expected, strict=True):
            for a, b in zip(left, right, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()
