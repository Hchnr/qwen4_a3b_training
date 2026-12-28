import os
from copy import deepcopy
from types import SimpleNamespace

import pytest


def test_compile_preserves_parameters_and_hooks_installed_after_wrapping():
    torch = pytest.importorskip("torch")
    from torch._dynamo.utils import counters

    from qwen_sft.megatron.compile import compile_model

    class VisionLanguageStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = torch.nn.Linear(5, 5)
            self.language_model = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.SiLU(), torch.nn.Linear(7, 3))

        def forward(self, inputs):
            embeds = inputs.clone()
            embeds[::2] = self.vision(inputs[::2])
            return self.language_model(embeds)

    model = VisionLanguageStage()
    eager = deepcopy(model)
    params = dict(model.named_parameters())
    graphs_before = counters["stats"]["unique_graphs"]

    stages = [model]
    assert compile_model(stages) is stages
    assert list(model.state_dict()) == list(eager.state_dict())
    assert all(param is params[name] for name, param in model.named_parameters())
    assert model._compiled_call_impl is None
    assert model.language_model._compiled_call_impl is not None

    for stage in (model, eager):
        stage.language_model.register_forward_pre_hook(lambda _module, args: (args[0] + 0.25,))
        stage.language_model.register_forward_hook(lambda _module, _args, output: output.square())

    for length in (4, 9):
        inputs = torch.randn(length, 5)
        expected = eager(inputs)
        actual = model(inputs)
        torch.testing.assert_close(actual, expected)
        expected.sum().backward()
        actual.sum().backward()

    assert counters["stats"]["unique_graphs"] > graphs_before
    assert model.vision.weight.grad.abs().max() > 0
    for compiled_param, eager_param in zip(model.parameters(), eager.parameters(), strict=True):
        torch.testing.assert_close(compiled_param.grad, eager_param.grad)


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_inductor_keeps_viewless_storage_rebinding_eager():
    import torch
    from megatron.core import utils

    from qwen_sft.megatron.compile import compile_model, megatron_compiler_boundaries

    class Stage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 7)

        def forward(self, inputs):
            view = self.projection(inputs).unsqueeze(1)
            return utils.make_viewless_tensor(view, requires_grad=True, keep_graph=True).sin()

    model = Stage()
    reference = deepcopy(model)
    original_boundary = utils._kernel_make_viewless_tensor
    compile_model([SimpleNamespace(language_model=model)])
    with megatron_compiler_boundaries():
        inputs = torch.randn(5, 4)
        output, expected = model(inputs), reference(inputs)
        torch.testing.assert_close(output, expected)
        output.sum().backward()
        expected.sum().backward()
    assert utils._kernel_make_viewless_tensor is original_boundary
    torch.testing.assert_close(model.projection.weight.grad, reference.projection.weight.grad)


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_inductor_uses_native_searchsorted_for_packed_boundaries():
    import torch
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from torch._inductor import lowering

    from qwen_sft.megatron.compile import megatron_compiler_boundaries

    def positions(offsets, tokens):
        return torch.searchsorted(offsets.to(torch.int64)[:-1], tokens, right=True) - 1

    searchsorted = torch.ops.aten.searchsorted.Tensor
    original = lowering.lowerings[searchsorted]
    original_gdn = GatedDeltaNet.pre_gated_delta_rule
    original_dtoh = MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize
    offsets = torch.tensor([0, 4, 7, 12], dtype=torch.int32)
    tokens = torch.arange(12)
    with megatron_compiler_boundaries():
        assert lowering.lowerings[searchsorted] is not original
        assert GatedDeltaNet.pre_gated_delta_rule is not original_gdn
        assert MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize is not original_dtoh
        compiled = torch.compile(positions, dynamic=True, fullgraph=True)
        torch.testing.assert_close(compiled(offsets, tokens), positions(offsets, tokens))
    assert lowering.lowerings[searchsorted] is original
    assert GatedDeltaNet.pre_gated_delta_rule is original_gdn
    assert MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize is original_dtoh


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_compiled_qwen38_keeps_gated_norm_bound_outside_dynamo(monkeypatch):
    import torch
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from torch._dynamo.testing import CompileCounter

    from qwen_sft.megatron.compile import megatron_compiler_boundaries

    # Exercise the real norm dispatcher and jit_fuser method without creating
    # the CUDA convolution or recurrent kernels of the GDN constructor.
    mixer = GatedDeltaNet.__new__(GatedDeltaNet)
    torch.nn.Module.__init__(mixer)
    mixer.config = SimpleNamespace(gdn_gated_output_norm_fusion=False)
    mixer.out_norm = torch.nn.LayerNorm(4)
    mixer.act_fn = torch.nn.functional.silu
    original_norm = GatedDeltaNet._apply_gated_norm
    observed = []

    def observe_norm(module, value, gate):
        observed.append(torch.compiler.is_compiling())
        return original_norm(module, value, gate)

    def forward(value, gate):
        return mixer._apply_gated_norm(value.sin(), gate[..., :4]).square()

    monkeypatch.setattr(GatedDeltaNet, "_apply_gated_norm", observe_norm)
    counter = CompileCounter()
    compiled = torch.compile(forward, backend=counter, dynamic=True)
    for length in (3, 7):
        value = torch.randn(2, length, 2, 4, requires_grad=True)
        gate = torch.randn(2, length, 2, 8, requires_grad=True)
        gradient_inputs = (value, gate, mixer.out_norm.weight)
        expected = forward(value, gate)
        expected_gradients = torch.autograd.grad(expected.sum(), gradient_inputs)
        observed.clear()
        with megatron_compiler_boundaries(tensor_parallel=True, qwen4=False):
            actual = compiled(value, gate)
            actual_gradients = torch.autograd.grad(actual.sum(), gradient_inputs)
        torch.testing.assert_close(actual, expected)
        assert observed == [False]
        for actual_grad, expected_grad in zip(actual_gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad)
            assert actual_grad.abs().max() > 0
    assert counter.frame_count >= 2
    assert GatedDeltaNet._apply_gated_norm is observe_norm


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_qwen35_bf16_te_linear_with_symbolic_metadata(monkeypatch):
    from dataclasses import dataclass

    import torch
    from torch._dynamo.testing import CompileCounter

    if torch.__version__.split(".")[:2] != ["2", "16"]:
        pytest.skip("requires the Torch 2.16 Transformer Engine stack")
    from transformer_engine.pytorch import Linear
    from transformer_engine.pytorch.dynamo.custom_op import _parse_arg_type

    from qwen_sft.megatron.compile import megatron_compiler_boundaries

    # Use TE's real argument packing and opaque object. Stand in for its CUDA
    # GEMM with a CPU BF16 linear so both gradients can be checked off-device.
    @dataclass
    class Args:
        inp: torch.Tensor
        rows: int

    plan = _parse_arg_type(Args)
    observed = []

    def cpu_projection(module, value):
        observed.append(torch.compiler.is_compiling())
        args = plan.unpack(plan.pack(Args(value, value.shape[0])))
        return torch.nn.functional.linear(args.inp, module.weight) / args.rows

    projection = Linear.__new__(Linear)
    torch.nn.Module.__init__(projection)
    projection.weight = torch.nn.Parameter(torch.randn((5, 4), dtype=torch.bfloat16))
    monkeypatch.setattr(Linear, "forward", cpu_projection)

    def forward(value):
        return projection(value.sin()).square()

    counter = CompileCounter()
    compiled = torch.compile(forward, backend=counter, dynamic=True)
    with megatron_compiler_boundaries(qwen4=False):
        assert Linear.forward is cpu_projection
    with megatron_compiler_boundaries(qwen4=False, qwen35_bf16=True):
        for rows in (3, 7):
            value = torch.randn(rows, 4, dtype=torch.bfloat16, requires_grad=True)
            expected = forward(value)
            observed.clear()
            actual = compiled(value)
            assert observed == [False]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for left, right in zip(
                torch.autograd.grad(actual.sum(), (value, projection.weight)),
                torch.autograd.grad(expected.sum(), (value, projection.weight)), strict=True,
            ):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert counter.frame_count >= 2
    assert Linear.forward is cpu_projection


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_compiled_qwen4_position_index_keeps_token_walk_eager(monkeypatch):
    import torch
    from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index
    from megatron.bridge.models.qwen.qwen4_exp.modeling import vl_model
    from megatron.core.packed_seq_params import PackedSeqParams
    from torch._dynamo.testing import CompileCounter

    from qwen_sft.megatron.compile import megatron_compiler_boundaries

    offsets = torch.tensor([0, 4096, 8192], dtype=torch.int32)
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=offsets, cu_seqlens_kv=offsets)
    tokens = torch.ones((1, 8192), dtype=torch.long)
    tokens[0, [12, 4108]] = 42
    tokens[0, [13, 4109]] = 43
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]])
    kwargs = {"image_grid_thw": grid, "packed_seq_params": packed}
    positions, deltas = get_rope_index(2, 43, 44, 42, tokens, **kwargs)
    compiling = []

    def observe_positions(*args, **kwargs):
        compiling.append(torch.compiler.is_compiling())
        return get_rope_index(*args, **kwargs)

    def forward(inputs, weight):
        ids, delta = vl_model.get_rope_index(2, 43, 44, 42, inputs, **kwargs)
        return weight * ids, delta

    assert vl_model.get_rope_index is get_rope_index
    monkeypatch.setattr(vl_model, "get_rope_index", observe_positions)
    counter = CompileCounter()
    weight = torch.tensor(0.25, requires_grad=True)
    with megatron_compiler_boundaries():
        actual, actual_deltas = torch.compile(forward, backend=counter, dynamic=True)(tokens, weight)
        actual.sum().backward()
    torch.testing.assert_close(actual, weight * positions)
    torch.testing.assert_close(actual_deltas, deltas)
    torch.testing.assert_close(weight.grad, positions.sum().to(weight.dtype))
    assert compiling == [False] and counter.frame_count > 0
    assert vl_model.get_rope_index is observe_positions


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_compiled_tensor_parallel_rng_setter_runs_outside_dynamo(monkeypatch):
    import torch
    from megatron.core.tensor_parallel import random as tp_random

    from qwen_sft.megatron.compile import megatron_compiler_boundaries

    compiling = []

    def set_rng_state(_state):
        compiling.append(torch.compiler.is_compiling())

    def forward(inputs):
        tp_random._set_cuda_rng_state(inputs)
        return inputs.sin()

    monkeypatch.setattr(tp_random, "_set_cuda_rng_state", set_rng_state)
    with megatron_compiler_boundaries():
        assert tp_random._set_cuda_rng_state is set_rng_state
    compiled = torch.compile(forward, backend="eager")
    with megatron_compiler_boundaries(tensor_parallel=True):
        value = torch.arange(4, dtype=torch.float32)
        torch.testing.assert_close(compiled(value), value.sin())
    assert compiling == [False]
    assert tp_random._set_cuda_rng_state is set_rng_state


@pytest.mark.parametrize("scope", ["language", "vision_units", "vision", "vlm"])
def test_static_qwen35_recompute_gradients_and_shape_reuse(scope):
    torch = pytest.importorskip("torch")
    from torch._dynamo.utils import counters
    from torch.utils.checkpoint import checkpoint

    from qwen_sft.megatron.compile import compile_model

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = torch.nn.Linear(4, 8)
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())])
            self.merger = torch.nn.Linear(8, 4)

        def forward(self, patches):
            output = self.patch_embed(patches)
            for layer in self.decoder.layers:
                output = checkpoint(layer, output, use_reentrant=True)
            return self.merger(output)

    class Stage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = Encoder()
            self.language_model = torch.nn.Linear(4, 6)

        def forward(self, words, pixels, image_mask):
            # Qwen3VLModel.forward transposes [S,B,H] to [B,S,H], performs
            # boolean patch-token assignment, then restores [S,B,H].
            fused = words.clone().transpose(0, 1).contiguous()
            fused[image_mask] = self.vision_model(pixels)
            return self.language_model(fused.transpose(0, 1).contiguous())

    torch.manual_seed(23)
    stage = Stage().to(torch.bfloat16)
    eager = deepcopy(stage)
    params = dict(stage.named_parameters())
    compile_model([stage], dynamic=False, vision=scope != "language",
                  vision_units=scope == "vision_units", vlm=scope == "vlm")
    assert (stage._compiled_call_impl is not None) == (scope == "vlm")
    assert (stage.language_model._compiled_call_impl is not None) == (scope != "vlm")
    assert (stage.vision_model._compiled_call_impl is not None) == (scope == "vision")
    for module in (stage.vision_model.patch_embed, *stage.vision_model.decoder.layers, stage.vision_model.merger):
        assert (module._compiled_call_impl is not None) == (scope == "vision_units")
    assert all(params[key] is value for key, value in stage.named_parameters())
    assert list(stage.state_dict()) == list(eager.state_dict())

    graph_counts = []
    for update, patch_rows in enumerate((3, 5, 3, 5)):
        tokens = torch.randn(12, 1, 4, dtype=torch.bfloat16)
        patches = torch.randn(patch_rows, 4, dtype=torch.bfloat16)
        mask = torch.zeros(1, 12, dtype=torch.bool)
        mask[0, torch.randperm(12)[:patch_rows]] = True
        actual = stage(tokens, patches, mask)
        expected = eager(tokens, patches, mask)
        torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.008)
        actual.float().sum().backward()
        expected.float().sum().backward()
        for compiled_param, eager_param in zip(stage.parameters(), eager.parameters(), strict=True):
            assert compiled_param.grad is not None and compiled_param.grad.abs().max() > 0
            torch.testing.assert_close(compiled_param.grad, eager_param.grad, atol=0.05, rtol=0.02)
        if update == 3:
            stem = stage.vision_model.patch_embed.weight
            merger = stage.vision_model.merger.weight
            before = (stem.detach().clone(), merger.detach().clone())
            torch.optim.SGD(stage.parameters(), lr=0.125).step()
            torch.optim.SGD(eager.parameters(), lr=0.125).step()
            assert not torch.equal(before[0], stem) and not torch.equal(before[1], merger)
            for got, ref in zip(stage.parameters(), eager.parameters(), strict=True):
                torch.testing.assert_close(got, ref, atol=0.008, rtol=0.02)
        graph_counts.append(counters["stats"]["unique_graphs"])
        stage.zero_grad(set_to_none=True)
        eager.zero_grad(set_to_none=True)
    assert graph_counts[1:] == [graph_counts[1]] * 3


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_static_dynamo_recompile_limit_compiles_more_shapes_and_restores():
    import torch
    from torch._dynamo import config

    from qwen_sft.megatron.compile import megatron_compiler_boundaries

    def scale(x):
        return x * 0.5

    compiled_shapes = []

    def backend(graph, inputs):
        compiled_shapes.append(tuple(inputs[0].shape))
        return graph.forward

    # Leave the caller's pre-existing override intact after success and failure.
    with config.patch(recompile_limit=3):
        with megatron_compiler_boundaries(qwen4=False, qwen35_bf16=True):
            assert config.recompile_limit == 3
        with megatron_compiler_boundaries(qwen4=False, qwen35_bf16=True, recompile_limit=32):
            assert config.recompile_limit == 32
            fn = torch.compile(scale, backend=backend, dynamic=False)
            for length in range(2, 12):
                x = torch.ones(length)
                torch.testing.assert_close(fn(x), scale(x))
            assert compiled_shapes == [(i,) for i in range(2, 12)]
        assert config.recompile_limit == 3
        with pytest.raises(RuntimeError, match="training failed"):
            with megatron_compiler_boundaries(qwen4=False, qwen35_bf16=True, recompile_limit=32):
                assert config.recompile_limit == 32
                raise RuntimeError("training failed")
        assert config.recompile_limit == 3


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_qwen35_bf16_fused_gdn_boundary_keeps_native_call_and_compiles_both_sides(monkeypatch):
    import torch
    from torch._dynamo.testing import CompileCounter
    from megatron.core.fusions import fused_pre_gated_delta_rule as kernels
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from qwen_sft.megatron.compile import megatron_compiler_boundaries

    original = GatedDeltaNet._fused_streamed_pre_gated_delta_rule
    for bf16, fused in ((True, False), (False, True)):
        with megatron_compiler_boundaries(qwen4=False, qwen35_bf16=bf16, fused_gdn_input=fused):
            assert GatedDeltaNet._fused_streamed_pre_gated_delta_rule is original

    mixer = GatedDeltaNet.__new__(GatedDeltaNet)
    torch.nn.Module.__init__(mixer)
    mixer.qk_dim_local_tp = mixer.v_dim_local_tp = mixer.key_head_dim = mixer.value_head_dim = 2
    mixer.use_qk_l2norm, mixer.conv_bias = True, False
    mixer.conv1d = torch.nn.Conv1d(6, 6, 4, groups=6, bias=False, dtype=torch.bfloat16)
    mixer.A_log = torch.nn.Parameter(torch.rand(1))
    mixer.dt_bias = torch.nn.Parameter(torch.rand(1))
    cu = torch.tensor([0, 3, 8], dtype=torch.int32)
    ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.int32)
    observed = []

    def cpu_kernel(x, weight, bias, a_log, dt_bias, *, cu_seqlens, seq_idx, **kwargs):
        observed.append(torch.compiler.is_compiling())
        assert bias is None and cu_seqlens is cu and seq_idx is ids
        return x * weight.mean() + a_log + dt_bias

    monkeypatch.setattr(kernels, "fused_streamed_pre_gated_delta_rule", cpu_kernel)

    def caller(x):
        return mixer._fused_streamed_pre_gated_delta_rule(x.sin(), cu, ids).square()

    x = torch.randn(8, 1, 10, dtype=torch.bfloat16, requires_grad=True)
    reference = caller(x)
    inputs = (x, *mixer.parameters())
    expected = torch.autograd.grad(reference.sum(), inputs)
    observed.clear()
    captured = CompileCounter()
    with megatron_compiler_boundaries(qwen4=False, qwen35_bf16=True, fused_gdn_input=True):
        actual = torch.compile(caller, backend=captured, dynamic=False)(x)
        grads = torch.autograd.grad(actual.sum(), inputs)
    assert observed == [False] and captured.frame_count == 2
    assert GatedDeltaNet._fused_streamed_pre_gated_delta_rule is original
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for value, target in zip(grads, expected, strict=True):
        torch.testing.assert_close(value, target, rtol=0, atol=0)
