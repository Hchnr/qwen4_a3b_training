import sys
import weakref
from types import SimpleNamespace

import pytest

from qwen_sft.megatron.moe_dispatch_lifetime import release_dispatch_maps

torch = pytest.importorskip("torch")


class _Unpermute(torch.autograd.Function):
    """Model TE retaining the original row IDs for backward."""

    @staticmethod
    def forward(ctx, x, rows):
        ctx.save_for_backward(rows)
        return x.index_select(0, rows[:, 0].long())

    @staticmethod
    def backward(ctx, grad):
        (rows,) = ctx.saved_tensors
        return torch.zeros_like(grad).index_add_(0, rows[:, 0].long(), grad), None


class _Dispatcher:
    drop_and_pad = False

    def combine_postprocess(self, x):
        assert self.routing_map is not None
        out = _Unpermute.apply(x, self.reversed_local_input_permutation_mapping)
        self.probs = None
        return out


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            cuda_graph_impl="none", moe_training_matches_inference=False,
            overlap_moe_expert_parallel_comm=False, moe_shared_expert_overlap=False,
            moe_token_dispatcher_type="alltoall", moe_permute_fusion=True,
            moe_router_padding_for_quantization=False, moe_expert_capacity_factor=None,
            batch_invariant_mode=False, expert_model_parallel_size=8,
            expert_tensor_parallel_size=1, tensor_model_parallel_size=1,
            moe_router_topk=8, num_moe_experts=256,
        )
        self.fwd_execution_map = ["route", "expert_compute", "postprocess"]
        self.token_dispatcher = _Dispatcher()
        self.observations = []

    def forward(self, x, shift=1, width=513):
        dispatcher = self.token_dispatcher
        mask = dispatcher.routing_map = torch.zeros((len(x), 256), dtype=torch.bool)
        rows = dispatcher.reversed_local_input_permutation_mapping = torch.zeros(
            (len(x), width), dtype=torch.int32
        )
        rows[:, 0] = torch.arange(len(x)).roll(shift)
        dispatcher.probs = x
        self.observations.append((torch.is_grad_enabled(), weakref.ref(mask), weakref.ref(rows)))
        return self.postprocess(x, None)

    def postprocess(self, output, shared_expert_output):
        return self.token_dispatcher.combine_postprocess(output)


@pytest.fixture
def layer(monkeypatch):
    package = "megatron.core.transformer.moe."
    mode = SimpleNamespace(is_active=lambda: False)
    monkeypatch.setitem(sys.modules, package + "moe_layer",
                        SimpleNamespace(MoELayer=_Layer, InferenceMode=mode))
    monkeypatch.setitem(sys.modules, package + "token_dispatcher",
                        SimpleNamespace(MoEAlltoAllTokenDispatcher=_Dispatcher))
    return _Layer()


def test_dispatch_maps_survive_only_as_long_as_backward_needs_them(layer):
    x = torch.arange(5.0, requires_grad=True)
    with release_dispatch_maps():
        first = layer(x, 1)
        second = layer(x, 2)
        for _, mask, rows in layer.observations:
            assert mask() is None and rows() is not None
        assert layer.token_dispatcher.reversed_local_input_permutation_mapping is None
        torch.testing.assert_close(first, x.roll(1))
        torch.testing.assert_close(second, x.roll(2))
        weights = torch.arange(5.0)
        ((first + 2 * second) * weights).sum().backward()
        torch.testing.assert_close(x.grad, weights.roll(-1) + 2 * weights.roll(-2))
        assert all(rows() is None for _, _, rows in layer.observations)


def test_checkpoint_releases_original_and_replayed_maps(layer):
    from torch.utils.checkpoint import checkpoint

    x = torch.arange(5.0, requires_grad=True)
    with release_dispatch_maps():
        y = checkpoint(layer, x, use_reentrant=True, preserve_rng_state=False)
        assert layer.observations[0][1]() is layer.observations[0][2]() is None
        y.square().sum().backward()
        torch.testing.assert_close(x.grad, 2 * x)
        assert [enabled for enabled, _, _ in layer.observations] == [False, True]
        assert all(mask() is rows() is None for _, mask, rows in layer.observations)


@pytest.mark.parametrize("case", ["eval", "inference", "graphs", "partial", "subclass", "layout"])
def test_skip_unverified_paths(layer, case):
    if case == "eval":
        layer.eval()
    elif case == "graphs":
        layer.config.cuda_graph_impl = "transformer_engine"
    elif case == "partial":
        layer.fwd_execution_map = ["postprocess"]
    elif case == "subclass":
        layer.token_dispatcher = type("OtherDispatcher", (_Dispatcher,), {})()
    with release_dispatch_maps(), torch.inference_mode(case == "inference"):
        layer(torch.arange(5.0), width=512 if case == "layout" else 513)
    assert layer.token_dispatcher.routing_map is not None
    assert layer.token_dispatcher.reversed_local_input_permutation_mapping is not None


def test_failed_combine_leaves_state_and_restores_method(layer, monkeypatch):
    def fail(_):
        raise RuntimeError("combine failed")

    original = _Layer.postprocess
    monkeypatch.setattr(layer.token_dispatcher, "combine_postprocess", fail)
    with pytest.raises(RuntimeError, match="combine failed"), release_dispatch_maps():
        layer(torch.arange(5.0))
    assert _Layer.postprocess is original
    assert layer.token_dispatcher.routing_map is not None
    assert layer.token_dispatcher.reversed_local_input_permutation_mapping is not None
