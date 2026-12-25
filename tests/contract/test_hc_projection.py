from types import SimpleNamespace

import pytest


def test_projection_replay_preserves_gradients_and_consumes_layer_cache():
    torch = pytest.importorskip("torch")
    from qwen_sft.megatron.hc_projection import _replay
    from qwen_sft.megatron.hyper_connections import _joint_projection

    torch.manual_seed(29)
    tensors = [
        torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)
        for shape in ((1, 33, 8192), (256, 8192), (4, 8192))
    ]
    expected = _joint_projection(*tensors)
    grad = tuple(torch.randn_like(t) for t in expected)
    expected_grad = torch.autograd.grad(expected, tensors, grad)
    state = {"replay": False}
    checkpoint = SimpleNamespace(
        is_checkpointing=lambda: not state["replay"],
        is_activation_recomputing=lambda: state["replay"],
    )
    module = SimpleNamespace(_joint_projection=_joint_projection)
    owner = object()
    with _replay(module, checkpoint):
        with torch.no_grad():
            module._joint_projection(*tensors, owner=owner)
        state["replay"] = True
        actual = module._joint_projection(*tensors, owner=owner)
        actual_grad = torch.autograd.grad(actual, tensors, grad)
        for a, b in zip(
            (*actual, *actual_grad), (*expected, *expected_grad), strict=True
        ):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        with pytest.raises(RuntimeError, match="Missing HC projection"):
            module._joint_projection(*tensors, owner=owner)
    assert module._joint_projection is _joint_projection


def test_incomplete_projection_replay_is_rejected():
    torch = pytest.importorskip("torch")
    from qwen_sft.megatron.hc_projection import _replay

    native = lambda *args, **kwargs: (torch.zeros(1), torch.zeros(1))
    module = SimpleNamespace(_joint_projection=native)
    checkpoint = SimpleNamespace(
        is_checkpointing=lambda: True, is_activation_recomputing=lambda: False
    )
    with pytest.raises(RuntimeError, match="Incomplete HC projection"):
        with _replay(module, checkpoint):
            module._joint_projection(None, None, None, owner=object())
    assert module._joint_projection is native
