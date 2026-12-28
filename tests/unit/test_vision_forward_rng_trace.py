"""CPU checkpoint/RNG state contracts; no CUDA-graph behavior is inferred."""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint


@pytest.fixture
def rng_trace():
    path = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0/rng_trace.py"
    spec = importlib.util.spec_from_file_location("vision_forward_rng_trace", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rng_transition_reports_offset_without_guessing_random_values(rng_trace):
    a = torch.tensor([1, 2, 3], dtype=torch.uint8)
    b = torch.tensor([1, 2, 4], dtype=torch.uint8)
    before = rng_trace.describe(a, b, {"tp": a}, seed=11, offset=8)
    after = rng_trace.describe(b, a, {"tp": a}, seed=11, offset=16)
    result = rng_trace.transition(before, after)
    assert result["cuda_offset_delta"] == 8
    assert result["before"]["cuda_sha256"] != result["after"]["cuda_sha256"]
    assert rng_trace.transition(before, after | {"cuda_seed": 12})["cuda_offset_delta"] is None
    assert rng_trace.transition(before, after | {"cuda_offset": None})["cuda_offset_delta"] is None
    with pytest.raises(RuntimeError, match="CPU byte tensor"):
        rng_trace.describe(a.float(), b, {}, seed=1, offset=0)


def test_reentrant_rng_restoration_and_ga4_two_baselines_candidate():
    class RandomLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 4))

        def forward(self, x):
            return (x @ self.weight) * (torch.rand_like(x) > 0.3)

    with torch.random.fork_rng():
        torch.manual_seed(27)
        first = RandomLayer()
        lanes = {name: copy.deepcopy(first) for name in ("baseline_a", "baseline_b", "candidate")}
        optimizers = {name: torch.optim.AdamW(model.parameters(), lr=1e-4) for name, model in lanes.items()}
        torch.manual_seed(777)
        initial_rng = torch.get_rng_state().clone()
        states = {name: initial_rng.clone() for name in lanes}
        inputs = torch.Generator().manual_seed(99)
        for step in range(3):
            for optimizer in optimizers.values():
                optimizer.zero_grad()
            for slot in range(4):
                data = torch.randn((2, 4), generator=inputs)
                outputs, input_grads, gradients, traces = {}, {}, {}, {}
                for name, layer in lanes.items():
                    torch.set_rng_state(states[name])
                    x = data.clone().requires_grad_()
                    records = []

                    def forward(value):
                        stage = "recompute" if torch.is_grad_enabled() else "forward"
                        if name == "candidate" and stage == "forward":
                            saved = torch.get_rng_state().clone()
                            # Simulates extra warmup/capture; this is not a CUDA graph.
                            with torch.no_grad():
                                layer(value)
                                layer(value)
                            torch.set_rng_state(saved)
                        before = torch.get_rng_state().clone()
                        output = layer(value)
                        records.append((stage, before, torch.get_rng_state().clone()))
                        return output

                    output = checkpoint(forward, x, use_reentrant=True)
                    after_forward = torch.get_rng_state().clone()
                    output.square().sum().backward()
                    after_backward = torch.get_rng_state().clone()
                    assert torch.equal(after_forward, after_backward)
                    assert [r[0] for r in records] == ["forward", "recompute"]
                    assert torch.equal(records[0][1], records[1][1])
                    assert torch.equal(records[0][2], records[1][2])
                    states[name] = after_backward
                    outputs[name], input_grads[name] = output.detach().clone(), x.grad.clone()
                    gradients[name] = {k: p.grad.clone() for k, p in layer.named_parameters()}
                    traces[name] = records
                for name in ("baseline_b", "candidate"):
                    torch.testing.assert_close(outputs[name], outputs["baseline_a"], atol=0, rtol=0)
                    torch.testing.assert_close(input_grads[name], input_grads["baseline_a"], atol=0, rtol=0)
                    assert torch.equal(traces[name][0][1], traces["baseline_a"][0][1])
                    assert torch.equal(traces[name][0][2], traces["baseline_a"][0][2])
                    for key in gradients[name]:
                        torch.testing.assert_close(gradients[name][key], gradients["baseline_a"][key], atol=0, rtol=0)
            for optimizer in optimizers.values():
                optimizer.step()
            for name in ("baseline_b", "candidate"):
                torch.testing.assert_close(lanes[name].weight, lanes["baseline_a"].weight, atol=0, rtol=0)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(optimizers[name].state[lanes[name].weight][key],
                                               optimizers["baseline_a"].state[lanes["baseline_a"].weight][key],
                                               atol=0, rtol=0)
