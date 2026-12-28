"""CPU correctness boundaries for the opt-in zero-dropout vision BDA graph."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.vision_bda_graph import VisionBDACapture, configure_vision_bda_graph
from qwen_sft.config import load_run_settings


def _aot_eager_compiler(fn, **kwargs):
    assert kwargs == {
        "backend": "inductor", "fullgraph": True, "dynamic": False,
        "options": {"triton.cudagraphs": True, "triton.cudagraph_unexpected_rerecord_limit": 2,
                    "emulate_precision_casts": True},
    }
    return torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=False)


def _native_factory():
    return pytest.importorskip("megatron.core.fusions.fused_bias_dropout").get_bias_dropout_add


def test_attention4_core22_recipe_changes_only_bda_graph_opt_in():
    configs = Path(__file__).resolve().parents[2] / "configs/run"
    stem = "qwen35_bf16_16128_g32_flashqla_core22_lrope_visionstack_headag_attn4"
    base = load_run_settings(configs / f"{stem}_validate24.toml")
    candidate = load_run_settings(configs / f"{stem}_bdagraph_validate24.toml")
    assert not base.train.vision_bda_cudagraphs
    assert candidate == replace(base, train=replace(base.train, vision_bda_cudagraphs=True))
    assert candidate.fingerprint != base.fingerprint
    assert candidate.gradient_accumulation(8) == 4


def test_bda_recipe_changes_only_opt_in_capture_and_rejects_unsupported_configs():
    configs = Path(__file__).resolve().parents[2] / "configs/run"
    base = load_run_settings(configs / "qwen35_bf16_16128_g32_flashqla_core21_compact_language_rope_visionstack_validate24.toml")
    trial = load_run_settings(configs / "qwen35_bf16_16128_g32_flashqla_core21_compact_lrope_visionstack_bdagraph_validate24.toml")
    assert trial == replace(base, train=replace(base.train, vision_bda_cudagraphs=True))
    assert trial.fingerprint != base.fingerprint
    for invalid in (
        replace(trial, train=replace(trial.train, vision_bda_cudagraphs=1)),
        replace(trial, train=replace(trial.train, vision_layer_cudagraphs=True)),
        replace(trial, train=replace(trial.train, compile_static=False)),
        replace(trial, train=replace(trial.train, fp8="hybrid")),
        replace(trial, parallel=replace(trial.parallel, pp=2)),
        replace(trial, parallel=replace(trial.parallel, tp=2)),
        replace(trial, parallel=replace(trial.parallel, cp=2)),
    ):
        with pytest.raises(ValueError):
            invalid.validate()


@pytest.mark.parametrize("residual_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_native_bda_outputs_gradients_and_no_saved_tensors(residual_dtype, with_bias):
    native = _native_factory()(True, False)
    capture = VisionBDACapture(compiler=_aot_eager_compiler)(True, False)
    torch.manual_seed(341)
    values = (torch.randn(3, 1, 8, dtype=torch.bfloat16),
              torch.randn(8, dtype=torch.bfloat16) if with_bias else None,
              torch.randn(3, 1, 8, dtype=residual_dtype))
    x, bias, residual = (v.detach().clone().requires_grad_() if v is not None else None for v in values)
    rx, rbias, rresidual = (v.detach().clone().requires_grad_() if v is not None else None for v in values)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda v: saved.append(v) or v, lambda v: v):
        actual = capture((x, bias), residual, 0.0)
        actual.float().sum().backward()
    expected = native((rx, rbias), rresidual, 0.0)
    expected.float().sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_input, expected_input in zip((x, bias, residual), (rx, rbias, rresidual), strict=True):
        if actual_input is not None:
            assert not torch._C._is_alias_of(actual, actual_input)
            torch.testing.assert_close(actual_input.grad, expected_input.grad, rtol=0, atol=0)
    assert not saved, "BDA must not retain intermediates for backward"


@pytest.mark.parametrize("alias", ["residual", "bias"])
def test_input_aliases_match_native_without_mutation(alias):
    native = _native_factory()(True, False)
    candidate = VisionBDACapture(compiler=_aot_eager_compiler)(True, False)
    x = torch.arange(1, 9, dtype=torch.bfloat16).reshape(2, 1, 4).requires_grad_()
    reference = x.detach().clone().requires_grad_()
    before = x.detach().clone()
    residual = x if alias == "residual" else torch.ones_like(x)
    rresidual = reference if alias == "residual" else torch.ones_like(reference)
    bias = None if alias == "residual" else x[0, 0]
    rbias = None if alias == "residual" else reference[0, 0]
    actual = candidate((x, bias), residual, 0.0)
    expected = native((reference, rbias), rresidual, 0.0)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference.grad, rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)


def test_unsupported_paths_fail_closed():
    capture = VisionBDACapture(compiler=lambda fn, **kwargs: fn)
    assert getattr(capture._eager_apply, "_torchdynamo_disable", False)
    with pytest.raises(ValueError, match="training"):
        capture(False, False)
    with pytest.raises(ValueError, match="training"):
        capture(True, 1)
    with pytest.raises(ValueError, match="unfused"):
        capture(True, True)
    bda = capture(True, False)
    x = torch.ones(2, 1, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="zero dropout"):
        bda((x, None), x, 0.1)
    with pytest.raises(ValueError, match="native .*tuple"):
        bda([x, None], x, 0.0)
    with pytest.raises(ValueError, match="BF16 activations"):
        bda((x.float(), None), x, 0.0)
    with pytest.raises(ValueError, match="equal activation"):
        bda((x, None), x[:1], 0.0)
    with pytest.raises(ValueError, match="hidden-size bias"):
        bda((x, torch.ones(5, dtype=x.dtype)), x, 0.0)
    with pytest.raises(ValueError, match="hidden dimension"):
        bda((x[0, 0, 0], None), x[0, 0, 0], 0.0)

    class TensorSubclass(torch.Tensor):
        pass

    with pytest.raises(ValueError, match="ordinary activation"):
        bda((x.as_subclass(TensorSubclass), None), x, 0.0)


def test_captured_result_aliasing_input_is_rejected():
    capture = VisionBDACapture(compiler=lambda fn, **kwargs: lambda x, residual: x)(True, False)
    x = torch.ones(2, 1, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="aliases"):
        capture((x, None), x, 0.0)
    with pytest.raises(RuntimeError, match="aliases"):
        capture((x, torch.ones(4, dtype=x.dtype)), x, 0.0)


@pytest.mark.parametrize("residual_dtype", [torch.bfloat16, torch.float32])
def test_bias_is_prepared_eagerly_before_two_input_graph(residual_dtype):
    seen = []

    def compiler(fn, **kwargs):
        def run(*args):
            assert len(args) == 2
            seen.append(args)
            return fn(*args)
        return run

    bda = VisionBDACapture(compiler=compiler)(True, False)
    x = torch.arange(8, dtype=torch.bfloat16).view(2, 1, 4).requires_grad_()
    bias = nn.Parameter(torch.arange(4, dtype=torch.bfloat16) / 8)
    residual = torch.ones(x.shape, dtype=residual_dtype, requires_grad=True)
    result = bda((x, bias), residual, 0.0)
    prepared, graph_residual = seen[0]
    assert graph_residual is residual and prepared.dtype == residual_dtype
    assert not torch._C._is_alias_of(prepared, x) and not torch._C._is_alias_of(prepared, bias)
    expected_prepared = x.to(residual_dtype) + bias.to(residual_dtype)
    torch.testing.assert_close(prepared, expected_prepared, rtol=0, atol=0)
    result.sum().backward()
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 2), rtol=0, atol=0)


def test_fresh_bda_clone_survives_native_graph_output_invalidation():
    captured = []

    def compiler(fn, **kwargs):
        def run(*args):
            output = fn(*args)
            captured.append(output)
            return output
        return run

    bda = VisionBDACapture(compiler=compiler)(True, False)
    x = torch.ones(2, 1, 4, dtype=torch.bfloat16, requires_grad=True)
    bias = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    residual = torch.ones_like(x, requires_grad=True)
    output = bda((x, bias), residual, 0.0)
    raw, = captured
    assert not torch._C._is_alias_of(output, raw)
    torch._C._set_storage_access_error_msg(raw, "native graph output overwritten")
    with pytest.raises(RuntimeError, match="native graph output overwritten"):
        raw.sum()
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)
    torch.testing.assert_close(residual.grad, torch.ones_like(residual), rtol=0, atol=0)
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 2), rtol=0, atol=0)


def test_factory_changes_only_checked_vision_layers_and_is_atomic():
    native = _native_factory()
    layers = [SimpleNamespace(self_attn_bda=native, mlp_bda=native, hidden_dropout=0.0,
                              config=SimpleNamespace(bias_dropout_fusion=False)) for _ in range(3)]
    language_layer = SimpleNamespace(self_attn_bda=native, mlp_bda=native, hidden_dropout=0.0)
    model = SimpleNamespace(vision_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers)),
                            language_model=SimpleNamespace(decoder=SimpleNamespace(layers=[language_layer])))
    original = [layer.self_attn_bda for layer in layers]
    layers[-1].hidden_dropout = 0.1
    with pytest.raises(ValueError, match="zero hidden dropout"):
        configure_vision_bda_graph(model, compiler=lambda fn, **kwargs: fn)
    assert [layer.self_attn_bda for layer in layers] == original
    layers[-1].hidden_dropout = 0.0
    layers[-1].config.bias_dropout_fusion = True
    with pytest.raises(ValueError, match="unfused"):
        configure_vision_bda_graph(model, compiler=lambda fn, **kwargs: fn)
    assert [layer.self_attn_bda for layer in layers] == original
    layers[-1].config.bias_dropout_fusion = False
    assert configure_vision_bda_graph(model, compiler=lambda fn, **kwargs: fn) is model
    assert all(isinstance(layer.self_attn_bda, VisionBDACapture) for layer in layers)
    assert all(layer.self_attn_bda is layer.mlp_bda for layer in layers)
    assert language_layer.self_attn_bda is native and language_layer.mlp_bda is native


def test_three_layers_ga4_reentrant_checkpoint_forward_grad_and_updates():
    native = _native_factory()(True, False)
    candidate = VisionBDACapture(compiler=_aot_eager_compiler)(True, False)

    class Block(nn.Module):
        def __init__(self, bda):
            super().__init__()
            self.weight = nn.Parameter(torch.arange(1, 5, dtype=torch.bfloat16) / 16)
            self.bias = nn.Parameter(torch.arange(4, dtype=torch.bfloat16) / 32)
            self.bda = bda

        def forward(self, x):
            return self.bda((x * self.weight, self.bias), x, 0.0)

    reference = nn.ModuleList(Block(native) for _ in range(3))
    trial = nn.ModuleList(Block(candidate) for _ in range(3))
    torch.manual_seed(812)
    for _step in range(3):
        for block in (*reference, *trial):
            block.zero_grad(set_to_none=True)
        for slot in range(4):
            sizes = (5, 8) if slot % 2 == 0 else (8, 5)
            data = torch.randn(sum(sizes), 1, 4, dtype=torch.bfloat16)
            upstream = torch.randn_like(data)
            upstream[sizes[0]:] = 0
            inputs = [data.detach().clone().requires_grad_() for _ in range(2)]
            outputs = []
            for source, blocks in zip(inputs, (reference, trial), strict=True):
                y = source
                for block in blocks:
                    y = checkpoint(block, y, use_reentrant=True)
                y.backward(upstream)
                outputs.append(y)
                assert not source.grad[sizes[0]:].count_nonzero()
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
            torch.testing.assert_close(inputs[0].grad, inputs[1].grad, rtol=0, atol=0)
            for left, right in zip(reference.parameters(), trial.parameters(), strict=True):
                torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
        with torch.no_grad():
            for left, right in zip(reference.parameters(), trial.parameters(), strict=True):
                left.sub_(left.grad * 0.001)
                right.sub_(right.grad * 0.001)
                torch.testing.assert_close(left, right, rtol=0, atol=0)
