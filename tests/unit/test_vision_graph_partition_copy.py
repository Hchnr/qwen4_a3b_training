"""CPU guards for experimental graph-output isolation; not a CUDA correctness gate."""

import pytest
import torch
import gc
import weakref

from qwen_sft.megatron.vision_graph_partition_copy import (
    isolate_partition_outputs,
    snapshot_partition_inputs,
)


def test_copy_preserves_values_shape_stride_offset_and_gradients():
    source = torch.arange(40, dtype=torch.float32, requires_grad=True)
    output = source[3:15].reshape(3, 4).t()
    isolated, sentinel, none = isolate_partition_outputs([output, 9, None], ())
    assert (sentinel, none) == (9, None)
    assert isolated.shape == output.shape and isolated.stride() == output.stride()
    assert isolated.storage_offset() == output.storage_offset()
    assert not torch._C._is_alias_of(isolated, output)
    torch.testing.assert_close(isolated, output, atol=0, rtol=0)
    isolated.sum().backward()
    expected = torch.zeros_like(source)
    expected[3:15] = 1
    torch.testing.assert_close(source.grad, expected, atol=0, rtol=0)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("case", ["input_alias", "constant_alias", "output_alias", "duplicate", "overlap", "unknown"])
def test_unsafe_aliases_and_unknown_outputs_fail_closed(case, container):
    x = torch.arange(12.0)
    storage = snapshot_partition_inputs([x] if case == "input_alias" else [],
                                        [x] if case == "constant_alias" else [])
    output = x.view(3, 4)
    if case in ("output_alias", "duplicate"):
        outputs = [output, output if case == "duplicate" else output.view(2, 6)]
    elif case == "overlap":
        outputs = [x.as_strided((3, 3), (1, 1))]
    elif case == "unknown":
        outputs = [object()]
    else:
        outputs = [output]
    with pytest.raises(RuntimeError):
        isolate_partition_outputs(container(outputs), storage)


@pytest.mark.parametrize("container", [list, tuple])
def test_inductor_warmup_and_replay_preserve_container_and_gradients(container):
    x = torch.randn(3, 5, requires_grad=True)
    a, b = x.sin(), x.cos()
    outputs = container([a, b, 5, None])
    isolated = isolate_partition_outputs(outputs, snapshot_partition_inputs([x]))
    assert type(isolated) is container
    assert isolated[2:] == container([5, None])
    assert not torch._C._is_alias_of(isolated[0], a)
    assert not torch._C._is_alias_of(isolated[1], b)
    (isolated[0] + isolated[1]).sum().backward()
    torch.testing.assert_close(x.grad, x.cos() - x.sin())


@pytest.mark.parametrize("outputs", [{"out": torch.tensor(1)}, (v for v in [torch.tensor(1)]), [[torch.tensor(1)]]])
def test_unsupported_containers_and_nested_outputs_fail_closed(outputs):
    with pytest.raises(RuntimeError, match="unsupported vision graph partition output|unexpected vision graph partition output container"):
        isolate_partition_outputs(outputs, ())


def test_boxed_inputs_can_be_cleared_without_losing_alias_guard():
    x = torch.arange(8.0)
    boxed = [x]
    storage = snapshot_partition_inputs(boxed)
    boxed.clear()
    with pytest.raises(RuntimeError, match="aliased"):
        isolate_partition_outputs([x.view(2, 4)], storage)
    with pytest.raises(RuntimeError, match="unsupported vision graph partition input"):
        snapshot_partition_inputs([[x]])


@pytest.mark.parametrize("container", [list, tuple])
def test_exact_input_passthrough_preserves_identity_and_gradient(container):
    x = torch.arange(1.0, 5.0, requires_grad=True)
    fresh = x.square()
    output = isolate_partition_outputs(container([fresh, x]), snapshot_partition_inputs([x]))
    assert type(output) is container
    assert output[1] is x
    assert not torch._C._is_alias_of(output[0], fresh)
    (output[0] + output[1]).sum().backward()
    torch.testing.assert_close(x.grad, 2 * x.detach() + 1, atol=0, rtol=0)


def test_snapshot_has_only_weak_references_to_input():
    x = torch.ones(4)
    reference = weakref.ref(x)
    snapshot = snapshot_partition_inputs([x])
    assert snapshot[0].tensor_ref() is x
    del x
    gc.collect()
    assert reference() is None and snapshot[0].tensor_ref() is None


def test_same_storage_different_replay_identity_and_multiple_aliases_fail_closed():
    x = torch.arange(8.0)
    snapshot = snapshot_partition_inputs([x])
    # A replay may reconstruct another Tensor around the same storage. Equal
    # shape/stride/offset do not prove the identity and lifetime are the same.
    reconstructed = x.detach()
    assert reconstructed is not x and torch._C._is_alias_of(x, reconstructed)
    assert reconstructed.shape == x.shape and reconstructed.stride() == x.stride()
    with pytest.raises(RuntimeError, match="unchanged input identity"):
        isolate_partition_outputs([reconstructed], snapshot)
    with pytest.raises(RuntimeError, match="aliased vision graph partition outputs"):
        isolate_partition_outputs([x, x], snapshot)
    with pytest.raises(RuntimeError, match="unchanged input identity"):
        isolate_partition_outputs([x], snapshot_partition_inputs([x, x.view_as(x)]))
    with pytest.raises(RuntimeError, match="unchanged input identity"):
        isolate_partition_outputs([x], snapshot_partition_inputs([x, x]))


@pytest.mark.parametrize("kind", ["metadata", "inplace"])
def test_passthrough_rejects_input_changed_during_partition(kind):
    x = torch.ones(2, 3)
    snapshot = snapshot_partition_inputs([x])
    if kind == "metadata":
        x.transpose_(0, 1)
    else:
        x.add_(1)
    with pytest.raises(RuntimeError, match="unchanged input identity and metadata"):
        isolate_partition_outputs([x], snapshot)


def test_passthrough_does_not_mask_native_saved_tensor_lifetime_error():
    class SavesInput(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            value, = ctx.saved_tensors
            return grad * value

    x = torch.tensor([2.0], requires_grad=True)
    loss = SavesInput.apply(x)
    passed, = isolate_partition_outputs([x], snapshot_partition_inputs([x]))
    assert passed is x
    message = "Error: accessing tensor output of CUDAGraphs that has been overwritten"
    # This is the same Tensor-level error mechanism used by the pinned Trees
    # manager when it invalidates graph outputs, exercised on CPU deliberately.
    torch._C._set_storage_access_error_msg(x, message)
    with pytest.raises(RuntimeError, match="has been overwritten"):
        loss.backward()


def test_exact_parameter_input_and_constant_storage_aliases_and_gradients():
    parameter = torch.nn.Parameter(torch.tensor([0.25, 0.75, 1.25]))
    x = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
    snapshots = snapshot_partition_inputs([x, parameter], [parameter])
    with pytest.raises(RuntimeError, match="aliased"):
        isolate_partition_outputs([parameter.detach()], snapshots)
    with pytest.raises(RuntimeError, match="unsupported vision graph partition output"):
        isolate_partition_outputs([parameter], snapshots)
    isolated, = isolate_partition_outputs([x * parameter], snapshots)
    isolated.sum().backward()
    torch.testing.assert_close(parameter.grad, x.detach(), atol=0, rtol=0)
    torch.testing.assert_close(x.grad, parameter.detach(), atol=0, rtol=0)


def test_unknown_tensor_and_parameter_subclasses_rejected_with_type_only():
    class CustomTensor(torch.Tensor):
        pass

    class CustomParameter(torch.nn.Parameter):
        pass

    for instance, expected in (
        (torch.ones(3).as_subclass(CustomTensor), "CustomTensor"),
        (CustomParameter(torch.ones(3)), "CustomParameter"),
    ):
        with pytest.raises(RuntimeError) as caught:
            snapshot_partition_inputs([torch.zeros(2), instance])
        message = str(caught.value)
        assert "input[1]" in message and expected in message
        assert "tensor(" not in message and "0x" not in message


def test_unsupported_layout_diagnostic_does_not_render_tensor_values():
    sparse = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([37.0]), (2,))
    with pytest.raises(RuntimeError) as caught:
        snapshot_partition_inputs([], [sparse])
    message = str(caught.value)
    assert "constant[0]" in message and "torch.sparse_coo" in message
    assert "37" not in message and "0x" not in message


def test_reused_partition_buffer_isolated_across_four_saved_microbatches():
    class ReusingAOTPartition(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, scratch):
            scratch.copy_((x * weight).square())
            output, = isolate_partition_outputs([scratch], snapshot_partition_inputs([x, weight]))
            ctx.save_for_backward(x, weight, output)
            return output

        @staticmethod
        def backward(ctx, grad):
            x, weight, output = ctx.saved_tensors
            root = output.sqrt()  # Inputs/weights in this test are strictly positive.
            return grad * 2 * root * weight, (grad * 2 * root * x).sum().reshape_as(weight), None

    scratch = torch.empty(4)
    weight = torch.tensor(0.5, requires_grad=True)
    reference_weight = weight.detach().clone().requires_grad_()
    for step in range(3):
        weight.grad = None
        reference_weight.grad = None
        inputs = [torch.arange(1, 5.0).add(step + slot).requires_grad_() for slot in range(4)]
        twins = [x.detach().clone().requires_grad_() for x in inputs]
        losses = [ReusingAOTPartition.apply(x, weight, scratch).sum() for x in inputs]
        references = [(x * reference_weight).square().sum() for x in twins]
        torch.stack(losses).sum().backward()
        torch.stack(references).sum().backward()
        torch.testing.assert_close(weight.grad, reference_weight.grad, atol=0, rtol=0)
        for x, twin in zip(inputs, twins, strict=True):
            torch.testing.assert_close(x.grad, twin.grad, atol=0, rtol=0)
        with torch.no_grad():
            weight.sub_(weight.grad / 100_000)
            reference_weight.sub_(reference_weight.grad / 100_000)
        torch.testing.assert_close(weight, reference_weight, atol=0, rtol=0)


@pytest.mark.parametrize("container", [list, tuple])
def test_inductor_partition_wrapper_copies_boxed_results_and_preserves_errors(monkeypatch, container):
    from torch._inductor import compile_fx, config
    from qwen_sft.megatron.compile import _vision_cudagraph_rerecord_limit

    def native(model, *args, **kwargs):
        return model

    monkeypatch.setattr(compile_fx, "cudagraphify", native)
    options = {"triton.cudagraphs": True, "triton.cudagraph_unexpected_rerecord_limit": 2}
    with config.patch(options), _vision_cudagraph_rerecord_limit(copy_partition_outputs=True):
        def graph(boxed):
            output = boxed[0] * 3
            boxed.clear()
            return container([output, None, 4])

        compiled = compile_fx.cudagraphify(graph, mutated_input_idxs=())
        x = torch.arange(4.0, requires_grad=True)
        result = compiled([x])
        assert type(result) is container
        torch.testing.assert_close(result[0], x * 3)
        assert result[1:] == container([None, 4])
        result[0].sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 3))

        def alias(boxed):
            output = boxed[0].view(2, 2)
            boxed.clear()
            return [output]

        with pytest.raises(RuntimeError, match="aliased"):
            compile_fx.cudagraphify(alias)([x])
        with pytest.raises(RuntimeError, match="mutated inputs"):
            compile_fx.cudagraphify(graph, mutated_input_idxs=(0,))

        def overwritten(boxed):
            raise RuntimeError("native lifetime check")

        with pytest.raises(RuntimeError, match="native lifetime check"):
            compile_fx.cudagraphify(overwritten)([x])
