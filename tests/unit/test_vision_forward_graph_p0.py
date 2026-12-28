"""CPU-only P0 contracts; they do not establish TE/CUDA capture safety."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint


@pytest.fixture
def preflight():
    path = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0/preflight.py"
    spec = importlib.util.spec_from_file_location("vision_forward_p0_preflight", path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _key(preflight, **changes):
    values = dict(device="cpu", dtype=torch.bfloat16, hidden=4, offsets=(0, 3, 5), max_seqlen=3,
                  rope_shape=(5, 1, 1, 4), layer_start=0, layer_count=3)
    return preflight.thd_key(**(values | changes))


def test_exact_thd_boundaries_in_key_and_invalid_geometry_fails(preflight):
    assert _key(preflight) != _key(preflight, offsets=(0, 2, 5))
    for kwargs in (dict(offsets=(0, 4, 3)), dict(offsets=(0, 3, 5), max_seqlen=4),
                   dict(offsets=(0, 3, 5), rope_shape=(4, 1)), dict(layer_count=2),
                   dict(dtype=torch.float32), dict(offsets=(False, 3, 5))):
        with pytest.raises(ValueError):
            _key(preflight, **kwargs)


def test_input_output_metadata_aliases_and_unknown_tensor_subclass_fail(preflight):
    inp = torch.arange(8.)
    preflight.reject_aliases(inp, torch.zeros_like(inp), torch.ones(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="independent storage"):
        preflight.reject_aliases(inp, inp[2:])
    class Subclass(torch.Tensor):
        pass
    with pytest.raises(ValueError, match="ordinary strided"):
        preflight.reject_aliases(torch.ones(2).as_subclass(Subclass))


def test_parameter_lease_detects_mutation_and_replacement(preflight):
    value = torch.nn.Parameter(torch.ones(4))
    lease = preflight.ParameterLease([("weight", value)])
    lease.verify([("weight", value)])
    with torch.no_grad():
        value.add_(1)
    with pytest.raises(RuntimeError, match="version"):
        lease.verify([("weight", value)])
    with pytest.raises(RuntimeError, match="version"):
        lease.verify([("weight", torch.nn.Parameter(value.detach().clone()))])


def test_slot_cannot_be_reused_until_backward_and_all_events_finish(preflight):
    class Event:
        def __init__(self, ready):
            self.ready = ready
        def query(self):
            return self.ready
    slot = preflight.SlotLease(0)
    slot.acquire()
    with pytest.raises(RuntimeError, match="live microbatch"):
        slot.acquire()
    with pytest.raises(RuntimeError, match="backward"):
        slot.release_after_backward(backward_returned=False, stream_events=[Event(True)])
    with pytest.raises(RuntimeError, match="not complete"):
        slot.release_after_backward(backward_returned=True, stream_events=[Event(True), Event(False)])
    slot.release_after_backward(backward_returned=True, stream_events=[Event(True), Event(True)])
    slot.acquire()


class ToyLayer(torch.nn.Module):
    """Known pure, deterministic CPU math, with independent frame segments."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 4) * 0.1)

    def forward(self, x):
        frames = (x[:3], x[3:])
        return torch.cat([part + torch.tanh(part @ self.weight + part.mean(0)) for part in frames])


def toy_run(layers, value, precompute):
    if precompute:
        with torch.no_grad():
            static = []
            x = value
            for layer in layers:
                x = layer(x)
                static.append(x.clone())
    x = value
    for index, layer in enumerate(layers):
        if precompute:
            def call(inp, layer=layer, index=index):
                return layer(inp) if torch.is_grad_enabled() else static[index]
        else:
            call = layer
        x = checkpoint(call, x, use_reentrant=True)
    return x


@pytest.mark.parametrize("count", [1, 3])
def test_pure_cpu_toy_preserves_checkpoint_outputs_and_real_gradients(count):
    import copy
    torch.manual_seed(17)
    baseline = torch.nn.ModuleList([ToyLayer() for _ in range(count)])
    candidate = copy.deepcopy(baseline)
    for slot in range(4):
        torch.manual_seed(100 + slot)
        inp = torch.randn(5, 4)
        xs = [inp.clone().requires_grad_(), inp.clone().requires_grad_()]
        ys = [toy_run(baseline, xs[0], False), toy_run(candidate, xs[1], True)]
        for y in ys:
            y.square().sum().backward()
        torch.testing.assert_close(ys[0], ys[1], atol=0, rtol=0)
        torch.testing.assert_close(xs[0].grad, xs[1].grad, atol=0, rtol=0)
        for left, right in zip(baseline.parameters(), candidate.parameters(), strict=True):
            torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
    shifted = inp.clone()
    shifted[3:] += 5
    torch.testing.assert_close(toy_run(candidate, inp.requires_grad_(), True)[:3],
                               toy_run(candidate, shifted.requires_grad_(), True)[:3], atol=0, rtol=0)


def test_real_te_fsdp_backend_fails_closed(preflight):
    with pytest.raises(RuntimeError, match="opaque TE side effects"):
        preflight.require_real_te_fsdp_proof()


def test_visible_rng_and_buffer_changes_are_detected(preflight, monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("vision_forward_p0_capture", directory / "capture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = (torch.tensor([1]), torch.tensor([2]), {"buffer": torch.tensor([3])},
                {"tracker": torch.tensor([4])})
    assert not any(module._observed_diff(original, original).values())
    cases = [((torch.tensor([9]), *original[1:]), "torch_cpu_rng_changed"),
             ((*original[:1], torch.tensor([9]), *original[2:]), "torch_cuda_rng_changed"),
             ((*original[:2], {"buffer": torch.tensor([9])}, original[3]), "named_buffers_changed"),
             ((*original[:3], {"tracker": torch.tensor([9])}), "megatron_rng_tracker_changed"),
             ((*original[:3], {}), "megatron_rng_tracker_changed")]
    for changed, kind in cases:
        assert module._observed_diff(original, changed)[kind]
        with pytest.raises(RuntimeError, match=kind):
            module._require_same_observed(original, changed, "warmup")
    nan = torch.tensor([float("nan")])
    assert module._bitwise_equal(nan, nan.clone())
    nonfinite = (*original[:2], {"bad": nan}, original[3])
    assert module._observed_diff(nonfinite, nonfinite)["named_buffers_nonfinite"] == ["bad"]
    with pytest.raises(RuntimeError, match="named_buffers_nonfinite"):
        module._require_same_observed(nonfinite, nonfinite, "warmup")


def test_uncaptured_cpu_forward_can_change_rng_and_buffer(preflight, monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("vision_forward_p0_capture_cpu", directory / "capture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Stateful(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("counter", torch.zeros(1))

        def forward(self, value):
            self.counter.add_(1)
            return value + torch.rand_like(value)

    layer = Stateful()
    with torch.random.fork_rng():
        before = (torch.random.get_rng_state().clone(), torch.tensor([0]),
                  {k: v.clone() for k, v in layer.named_buffers()}, {})
        with torch.no_grad():
            layer(torch.ones(2))
        after = (torch.random.get_rng_state().clone(), torch.tensor([0]),
                 {k: v.clone() for k, v in layer.named_buffers()}, {})
    diff = module._observed_diff(before, after)
    assert diff["torch_cpu_rng_changed"]
    assert diff["named_buffers_changed"] == ["counter"]
