"""CPU negative contracts for THD forward isolation and stale graph leases."""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def modules(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0"
    monkeypatch.syspath_prepend(str(directory))
    result = []
    for name in ("lifecycle", "perturb"):
        spec = importlib.util.spec_from_file_location(f"vision_forward_{name}", directory / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        result.append(mod)
    return result


def test_optimizer_generation_invalidates_even_if_tensor_version_is_bypassed(modules):
    lifecycle, _ = modules
    parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
    clock = lifecycle.GenerationClock()
    old = clock.lease([("weight", parameter)])
    old.verify([("weight", parameter)])
    before_version = parameter._version
    clock.before_optimizer_step()
    # Some fused optimizers mutate storage without bumping the Python Tensor
    # version; the explicit optimizer generation must still reject the lease.
    parameter.data.add_(1)
    assert parameter._version == before_version
    with pytest.raises(RuntimeError, match="invalidated"):
        old.verify([("weight", parameter)])
    current = clock.lease([("weight", parameter)])
    current.verify([("weight", parameter)])
    with torch.no_grad():
        parameter.add_(1)
    with pytest.raises(RuntimeError, match="version"):
        current.verify([("weight", parameter)])


def test_storage_rebinding_invalidates_even_if_parameter_identity_is_same(modules):
    lifecycle, _ = modules
    parameter = torch.nn.Parameter(torch.ones(2))
    lease = lifecycle.GenerationClock().lease([("weight", parameter)])
    parameter.data = parameter.detach().clone()
    with pytest.raises(RuntimeError, match="storage"):
        lease.verify([("weight", parameter)])


def test_stale_guarded_graph_fails_before_any_replay(modules, monkeypatch):
    lifecycle, _ = modules
    directory = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("vision_guarded_capture", directory / "guarded_capture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    layer = torch.nn.Linear(2, 2)
    clock = lifecycle.GenerationClock()
    fake_graph = object.__new__(mod.GuardedRNGCapturedLayer)
    fake_graph.layer = layer
    fake_graph.generation_lease = clock.lease(layer.named_parameters())
    clock.before_optimizer_step()
    # Invalid arguments would fail in the native replay if it were ever called.
    with pytest.raises(RuntimeError, match="invalidated"):
        fake_graph.replay(None, None, None)


def test_all_frames_perturbed_against_two_identical_cpu_models(modules):
    _, perturb = modules
    torch.manual_seed(10)
    base = torch.nn.Linear(4, 4).eval()
    candidate = copy.deepcopy(base)
    inputs = torch.randn(9, 4)
    offsets = (0, 2, 5, 9)
    with torch.no_grad():
        originals = [model(inputs) for model in (base, candidate)]
        assert torch.equal(*originals)
        for frame in range(3):
            changed = inputs.clone()
            changed[offsets[frame]:offsets[frame + 1]].add_(1)
            for model, original in zip((base, candidate), originals, strict=True):
                result = perturb.frame_isolation(original, model(changed), offsets, frame)
                assert result["other_frames_bitwise_equal"]
                assert result["perturbed_frame_changed"]
                assert result["other_frames_max_abs"] == 0


def test_frame_isolation_rejects_cross_frame_coupling_and_invalid_layout(modules):
    _, perturb = modules
    value = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    changed = value.clone()
    changed[0] += 1
    result = perturb.frame_isolation(value, changed + 1, (0, 2, 6), 0)
    assert not result["other_frames_bitwise_equal"] and result["other_frames_max_abs"] == 1
    for offsets in ((0, 2, 5), (0, 4, 3, 6), (0, 6)):
        with pytest.raises(ValueError, match="offsets"):
            perturb.frame_isolation(value, changed, offsets, 0)
    bad = changed.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite"):
        perturb.frame_isolation(value, bad, (0, 2, 6), 0)
