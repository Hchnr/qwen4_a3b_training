"""CPU contracts for the opt-in static vision-layer CUDA Graph configuration."""

from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.compile import compile_model, vision_cudagraph_microbatches


_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "run"


def test_fixed_16128_recipe_only_changes_vision_layer_capture():
    base = load_run_settings(_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed.toml")
    trial = load_run_settings(_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_vision_cudagraph.toml")
    assert trial == replace(base, train=replace(base.train, vision_layer_cudagraphs=True))
    assert trial.sft.pack_token_budget == 16128 and trial.gradient_accumulation(8) == 4
    assert trial.train.train_iters == 8 and trial.train.fp8 is None and trial.train.precision == "bf16"
    assert trial.parallel.torch_fsdp2 and trial.data.mode == "fixed" and trial.data.fixed_device_inputs
    assert trial.train.compile_static and trial.train.compile_vision_units
    assert trial.fingerprint != base.fingerprint
    for invalid in (
        replace(trial, train=replace(trial.train, vision_layer_cudagraphs=1)),
        replace(trial, train=replace(trial.train, compile_static=False)),
        replace(trial, train=replace(trial.train, compile_vision_units=False)),
        replace(trial, train=replace(trial.train, fp8="hybrid")),
        replace(trial, train=replace(trial.train, precision="fp16")),
        replace(trial, data=replace(trial.data, mode="weighted", fixed_sources=(), fixed_device_inputs=False)),
        replace(trial, parallel=replace(trial.parallel, torch_fsdp2=False)),
        replace(trial, parallel=replace(trial.parallel, pp=2)),
    ):
        with pytest.raises(ValueError):
            invalid.validate()


@pytest.mark.parametrize("override", [
    {"pipeline_model_parallel_size": 2}, {"virtual_pipeline_model_parallel_size": 2},
    {"overlap_moe_expert_parallel_comm": True},
])
def test_manual_generation_rejects_delayed_backward(override):
    cfg = dict(pipeline_model_parallel_size=1, virtual_pipeline_model_parallel_size=None,
               overlap_moe_expert_parallel_comm=False)
    with pytest.raises(ValueError, match="immediately after each microbatch"):
        vision_cudagraph_microbatches(lambda *_: None, SimpleNamespace(**(cfg | override)))


def test_one_generation_per_microbatch_includes_all_recomputation(monkeypatch):
    marks, calls = [], []
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: marks.append(len(marks) + 1))

    def native_forward(iterator, model):
        x = next(iterator)

        def layer(x, weight):
            calls.append((marks[-1], weight.item(), torch.is_grad_enabled()))
            return x * weight

        for weight in model:
            x = checkpoint(layer, x, weight, use_reentrant=True)
        return x

    schedule = SimpleNamespace(pipeline_model_parallel_size=1, virtual_pipeline_model_parallel_size=None,
                               overlap_moe_expert_parallel_comm=False)
    forward_step = vision_cudagraph_microbatches(native_forward, schedule)
    weights = [nn.Parameter(torch.tensor(float(i))) for i in (2, 3, 5)]
    iterator = iter(torch.tensor(float(i), requires_grad=True) for i in (1, 2, 3, 4))
    for microbatch in range(1, 5):
        forward_step(iterator, weights).backward()
        assert calls == ([(microbatch, w, False) for w in (2, 3, 5)]
                         + [(microbatch, w, True) for w in (5, 3, 2)])
        calls.clear()
    assert marks == [1, 2, 3, 4]
    assert [w.grad.item() for w in weights] == [150, 100, 60]


def test_rerecord_limit_only_follows_marked_compiled_regions(monkeypatch):
    from torch._inductor import compile_fx, config
    from torch._inductor.cudagraph_trees import CUDAGraphTreeManager
    from qwen_sft.megatron.compile import _vision_cudagraph_rerecord_limit

    original = CUDAGraphTreeManager.exceed_rerecord_limit
    node, function = None, object()
    manager = SimpleNamespace(num_rerecord={node: {function: 0}})

    def factory(model, *args, **kwargs):
        return model

    monkeypatch.setattr(compile_fx, "cudagraphify", factory)

    def probe(_inputs):
        return CUDAGraphTreeManager.exceed_rerecord_limit(manager, node, function)

    def raises(_inputs):
        assert probe(_inputs)
        raise ValueError("exercise runtime teardown")

    args = {"device_index": 0, "stack_traces": [], "is_backward": False, "is_inference": False}
    limit = "triton.cudagraph_unexpected_rerecord_limit"
    with (torch._dynamo.config.patch(inline_inbuilt_nn_modules=True),
          config.patch({limit: 19, "triton.cudagraphs": True})):
        with pytest.raises(LookupError):
            with _vision_cudagraph_rerecord_limit():
                assert config.triton.cudagraph_unexpected_rerecord_limit == 19
                plain = compile_fx.cudagraphify(probe, **args)
                with config.patch({limit: 2, "triton.cudagraphs": True}):
                    marked = compile_fx.cudagraphify(probe, **args)
                    marked_backward = compile_fx.cudagraphify(probe, **{**args, "is_backward": True})
                    marked_raising = compile_fx.cudagraphify(raises, **args)
                # These calls run after the per-module Inductor options have
                # gone out of scope, just as they do during training replay.
                for count, expected in ((0, False), (2, False), (3, True)):
                    manager.num_rerecord[node][function] = count
                    assert marked([]) is expected and marked_backward([]) is expected
                    assert plain([]) is False and probe([]) is False
                with pytest.raises(ValueError, match="runtime teardown"):
                    marked_raising([])
                assert plain([]) is False and probe([]) is False
                raise LookupError("exercise outer teardown")
        assert config.triton.cudagraph_unexpected_rerecord_limit == 19
        assert CUDAGraphTreeManager.exceed_rerecord_limit is original
        assert compile_fx.cudagraphify is factory

class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([0.15, 0.23, 0.31, 0.40]))
        self.visits = []

    def forward(self, hidden_states, *, attention_mask, rotary_pos_emb, packed_seq_params):
        self.visits.append((attention_mask, id(rotary_pos_emb), id(packed_seq_params)))
        return hidden_states + (hidden_states + rotary_pos_emb).tanh() * self.scale / 16


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(4, 4)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(_Layer() for _ in range(27))
        self.merger = nn.Linear(4, 4)

    def forward(self, pixels, rotary, packed):
        hidden = self.patch_embed(pixels)
        for layer in self.decoder.layers:
            apply_layer = partial(layer, attention_mask=None, rotary_pos_emb=rotary, packed_seq_params=packed)
            hidden = checkpoint(apply_layer, hidden, use_reentrant=True)
        return self.merger(hidden)


class _Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = _Vision()
        self.language_model = nn.Linear(4, 3)

    def forward(self, pixels, rotary, packed):
        return self.language_model(self.vision_model(pixels, rotary, packed))


@pytest.mark.parametrize("enabled", [False, True])
def test_compiler_scope_replay_kwargs_and_gradients(enabled, monkeypatch):
    # Inspect what production hands to nn.Module.compile. CPU forwards then
    # exercise the same module __call__, including the native checkpoint's replay.
    calls = {}

    def compile_spy(module, **kwargs):
        assert module not in calls
        calls[module] = deepcopy(kwargs)
        module._compiled_call_impl = module._call_impl

    monkeypatch.setattr(nn.Module, "compile", compile_spy)
    torch.manual_seed(812)
    stage = _Stage().bfloat16()
    reference = deepcopy(stage)
    stages = [stage]
    assert compile_model(stages, dynamic=False, vision=True, vision_units=True,
                         vision_layer_cudagraphs=enabled) is stages
    encoder = stage.vision_model
    expected_scope = {stage.language_model, encoder.patch_embed, *encoder.decoder.layers, encoder.merger}
    assert calls.keys() == expected_scope
    for module, kwargs in calls.items():
        capture = enabled and module in encoder.decoder.layers
        options = {"triton.cudagraphs": capture, "emulate_precision_casts": True}
        if capture:
            options["triton.cudagraph_unexpected_rerecord_limit"] = 2
        assert kwargs == {"backend": "inductor", "fullgraph": False, "dynamic": False, "options": options}
    assert stage.state_dict().keys() == reference.state_dict().keys()
    for lengths in ((4, 4, 9), (9, 4)):
        offsets = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
        packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q=offsets, cu_seqlens_kv=offsets)
        rotary = torch.randn(sum(lengths), 4, dtype=torch.bfloat16)
        x = torch.randn_like(rotary).requires_grad_()
        twin = x.detach().clone().requires_grad_()
        for model in (stage, reference):
            model.zero_grad(set_to_none=True)
            for layer in model.vision_model.decoder.layers:
                layer.visits.clear()
        y, expected = stage(x, rotary, packed), reference(twin, rotary, packed)
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        g = torch.randn_like(y)
        y.backward(g)
        expected.backward(g)
        for layer in encoder.decoder.layers:
            assert layer.visits == [(None, id(rotary), id(packed))] * 2
        torch.testing.assert_close(x.grad, twin.grad, atol=0, rtol=0)
        for param, ref in zip(stage.parameters(), reference.parameters(), strict=True):
            assert param.grad is not None and param.grad.count_nonzero() > 0
            torch.testing.assert_close(param.grad, ref.grad, atol=0, rtol=0)



def test_clone_boundary_preserves_gradients_and_non_tensor_context():
    from qwen_sft.megatron.compile import _clone_cudagraph_layer_output

    x = torch.randn(8, requires_grad=True)
    context = object()
    intermediate = x.square()
    wrapped = _clone_cudagraph_layer_output(lambda: (intermediate, context))
    hidden, result_context = wrapped()
    assert hidden.data_ptr() != intermediate.data_ptr()
    assert result_context is context
    hidden.sum().backward()
    torch.testing.assert_close(x.grad, 2 * x)

    scalar = torch.randn(4, requires_grad=True)
    old = scalar.square()
    copied = _clone_cudagraph_layer_output(lambda: old)()
    assert copied.data_ptr() != old.data_ptr()
    torch.testing.assert_close(torch.autograd.grad(copied.sum(), scalar)[0], 2 * scalar)

    with pytest.raises(TypeError, match="vision layer"):
        _clone_cudagraph_layer_output(lambda: (None, context))()


def test_clone_recipe_requires_graph_capture():
    base = load_run_settings(_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_vision_cudagraph.toml")
    trial = load_run_settings(_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_vision_cudagraph_clone.toml")
    assert trial == replace(base, train=replace(base.train, vision_cudagraph_clone_outputs=True))
    assert trial.fingerprint != base.fingerprint
    for invalid in (
        replace(base, train=replace(base.train, vision_cudagraph_clone_outputs=1)),
        replace(base, train=replace(base.train, vision_layer_cudagraphs=False, vision_cudagraph_clone_outputs=True)),
    ):
        with pytest.raises(ValueError):
            invalid.validate()


def test_clone_installed_outside_compiled_call(monkeypatch):
    calls = []
    def compile_spy(module, **kwargs):
        module._compiled_call_impl = module._call_impl
    monkeypatch.setattr(nn.Module, "compile", compile_spy)
    stage = _Stage().bfloat16()
    reference = deepcopy(stage)
    compile_model([stage], dynamic=False, vision=True, vision_units=True,
                  vision_layer_cudagraphs=True, vision_cudagraph_clone_outputs=True)
    for layer in stage.vision_model.decoder.layers:
        assert layer._compiled_call_impl.__name__ == "_call_impl"
    packed = SimpleNamespace(qkv_format="thd")
    x = torch.randn(17, 4, dtype=torch.bfloat16).requires_grad_()
    twin = x.detach().clone().requires_grad_()
    rotary = torch.randn_like(x)
    actual, expected = stage(x, rotary, packed), reference(twin, rotary, packed)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, twin.grad, rtol=0, atol=0)
    for param, ref in zip(stage.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref.grad, rtol=0, atol=0)
