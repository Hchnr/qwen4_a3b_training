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
