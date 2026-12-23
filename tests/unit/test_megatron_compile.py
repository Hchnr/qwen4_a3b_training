import os
from copy import deepcopy

import pytest


def test_compile_preserves_parameters_and_hooks_installed_after_wrapping():
    torch = pytest.importorskip("torch")
    from torch._dynamo.utils import counters

    from qwen4_train.megatron.compile import compile_model

    model = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.SiLU(), torch.nn.Linear(7, 3))
    eager = deepcopy(model)
    params = dict(model.named_parameters())
    graphs_before = counters["stats"]["unique_graphs"]

    stages = [model]
    assert compile_model(stages) is stages
    assert list(model.state_dict()) == list(eager.state_dict())
    assert all(param is params[name] for name, param in model.named_parameters())

    for stage in (model, eager):
        stage.register_forward_pre_hook(lambda _module, args: (args[0] + 0.25,))
        stage.register_forward_hook(lambda _module, _args, output: output.square())

    for length in (4, 9):
        inputs = torch.randn(length, 5)
        expected = eager(inputs)
        actual = model(inputs)
        torch.testing.assert_close(actual, expected)
        expected.sum().backward()
        actual.sum().backward()

    assert counters["stats"]["unique_graphs"] > graphs_before
    for compiled_param, eager_param in zip(model.parameters(), eager.parameters(), strict=True):
        torch.testing.assert_close(compiled_param.grad, eager_param.grad)


@pytest.mark.skipif(os.environ.get("QWEN4_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_inductor_keeps_viewless_storage_rebinding_eager():
    import torch
    from megatron.core import utils

    from qwen4_train.megatron.compile import compile_model, megatron_compiler_boundaries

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
    compile_model([model])
    with megatron_compiler_boundaries():
        inputs = torch.randn(5, 4)
        output, expected = model(inputs), reference(inputs)
        torch.testing.assert_close(output, expected)
        output.sum().backward()
        expected.sum().backward()
    assert utils._kernel_make_viewless_tensor is original_boundary
    torch.testing.assert_close(model.projection.weight.grad, reference.projection.weight.grad)


@pytest.mark.skipif(os.environ.get("QWEN4_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_inductor_uses_native_searchsorted_for_packed_boundaries():
    import torch
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from torch._inductor import lowering

    from qwen4_train.megatron.compile import megatron_compiler_boundaries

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


@pytest.mark.skipif(os.environ.get("QWEN4_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_compiled_qwen4_position_index_keeps_token_walk_eager(monkeypatch):
    import torch
    from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index
    from megatron.bridge.models.qwen.qwen4_exp.modeling import vl_model
    from megatron.core.packed_seq_params import PackedSeqParams
    from torch._dynamo.testing import CompileCounter

    from qwen4_train.megatron.compile import megatron_compiler_boundaries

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


@pytest.mark.skipif(os.environ.get("QWEN4_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_compiled_tensor_parallel_rng_setter_runs_outside_dynamo(monkeypatch):
    import torch
    from megatron.core.tensor_parallel import random as tp_random

    from qwen4_train.megatron.compile import megatron_compiler_boundaries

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


@pytest.mark.skipif(os.environ.get("QWEN4_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned Megatron checkout")
def test_tensor_parallel_compiles_around_native_language_model_loss():
    import torch
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpHybridModel
    from megatron.core.models.common.language_module.language_module import LanguageModule
    from torch._dynamo.testing import CompileCounter

    from qwen4_train.megatron.compile import megatron_compiler_boundaries

    compiling = []

    class Stage(torch.nn.Module):
        tp_group = None

        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 7)

        def vocab_parallel_cross_entropy(self, logits, labels, _group):
            compiling.append(torch.compiler.is_compiling())
            losses = torch.nn.functional.cross_entropy(
                logits.squeeze(1), labels.squeeze(1), reduction="none",
            )
            return losses.unsqueeze(1)

        def forward(self, inputs, labels):
            logits = self.projection(inputs).unsqueeze(1)
            return Qwen4ExpHybridModel.compute_language_model_loss(self, labels, logits).square()

    native_loss = LanguageModule.compute_language_model_loss
    assert Qwen4ExpHybridModel.compute_language_model_loss is native_loss
    with megatron_compiler_boundaries():
        assert Qwen4ExpHybridModel.compute_language_model_loss is native_loss

    model = Stage()
    reference = deepcopy(model)
    inputs = torch.randn(5, 4)
    labels = torch.arange(5).unsqueeze(0)
    expected = reference(inputs, labels)
    expected.sum().backward()
    compiling.clear()

    counter = CompileCounter()
    compiled = torch.compile(model, backend=counter, dynamic=True)
    with megatron_compiler_boundaries(tensor_parallel=True):
        actual = compiled(inputs, labels)
        actual.sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.projection.weight.grad, reference.projection.weight.grad)
    assert compiling == [False] and counter.frame_count > 0
    assert Qwen4ExpHybridModel.compute_language_model_loss is native_loss
