"""CPU-only four-lane scheduling, metrics and checkpoint contracts."""

import copy
import importlib.util
import io
import itertools
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def multi(monkeypatch):
    base = Path(__file__).resolve().parents[2] / "tools"
    monkeypatch.syspath_prepend(str(base / "vision_forward_graph_p0"))
    monkeypatch.syspath_prepend(str(base / "vision_bda_graph_gate"))
    spec = importlib.util.spec_from_file_location("grouped_four_lane", base / "vision_forward_graph_p0/multilane.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_each_ga4_cycle_balances_positions_and_pairwise_precedence(multi):
    for step in range(6):
        orders = [multi.rotating_lanes(step, slot) for slot in range(4)]
        assert len(set(orders)) == 4
        for lane in multi.LANES:
            assert {order.index(lane) for order in orders} == {0, 1, 2, 3}
        for left, right in itertools.combinations(multi.LANES, 2):
            assert sum(order.index(left) < order.index(right) for order in orders) == 2
    for step, slot in ((-1, 0), (0, -1), (0, 4), (False, 0)):
        with pytest.raises(ValueError):
            multi.rotating_lanes(step, slot)


def test_four_way_comparisons_are_complete_and_nonfinite_is_a_hard_failure(multi):
    bundles = {lane: {"x": torch.ones(3), "y": torch.zeros(2)} for lane in multi.LANES}
    bundles["candidate_b"]["x"] = torch.tensor([1., 1., 2.])
    stream = io.StringIO()
    multi.write_comparisons(stream, rank=1, step=2, slot=3, category="gradient", bundles=bundles)
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(records) == 8
    assert {(r["trial"], r["reference"]) for r in records} == set(multi.PAIRS)
    assert not any("pass" in row for row in records)
    incomplete = {k: v for k, v in bundles.items() if k != "candidate_b"}
    with pytest.raises(RuntimeError, match="exactly four"):
        multi.write_comparisons(io.StringIO(), rank=0, step=0, slot=0, category="x", bundles=incomplete)
    bundles["candidate_b"]["x"][0] = float("nan")
    stream = io.StringIO()
    with pytest.raises(RuntimeError, match="nonfinite"):
        multi.write_comparisons(stream, rank=0, step=0, slot=0, category="gradient", bundles=bundles)
    assert any(json.loads(line)["metrics"]["actual_nonfinite"]["nan"] for line in stream.getvalue().splitlines())


def test_four_rotated_cpu_lanes_ga4_three_adam_updates(multi):
    path = Path(__file__).with_name("test_grouped_vision_checkpoint_cpu.py")
    spec = importlib.util.spec_from_file_location("grouped_cpu_reference", path)
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    with torch.random.fork_rng():
        torch.manual_seed(23)
        first = torch.nn.ModuleList([support.RandomFrameLayer() for _ in range(3)])
        models = {lane: copy.deepcopy(first) for lane in multi.LANES}
        opts = {lane: torch.optim.AdamW(model.parameters(), lr=1e-4) for lane, model in models.items()}
        torch.manual_seed(100)
        initial_state = torch.get_rng_state().clone()
        states = {lane: initial_state.clone() for lane in multi.LANES}
        input_gen = torch.Generator().manual_seed(93)
        for step in range(3):
            for optimizer in opts.values():
                optimizer.zero_grad()
            for slot in range(4):
                data = torch.randn((7, 4), generator=input_gen)
                output = {}
                for lane in multi.rotating_lanes(step, slot):
                    output[lane] = support.run_lane(models[lane], states[lane], data,
                                                    grouped=(lane in multi.CANDIDATES))
                    assert torch.equal(output[lane][2], output[lane][3])
                    states[lane] = output[lane][3]
                for lane in multi.LANES[1:]:
                    for index in (0, 1):
                        torch.testing.assert_close(output[lane][index], output["baseline_a"][index], rtol=0, atol=0)
                    assert torch.equal(states[lane], states["baseline_a"])
                    for actual, baseline in zip(models[lane].parameters(), models["baseline_a"].parameters(), strict=True):
                        torch.testing.assert_close(actual.grad, baseline.grad, rtol=0, atol=0)
            for lane in multi.rotating_lanes(step, 0):
                opts[lane].step()
            for lane in multi.LANES[1:]:
                for actual, baseline in zip(models[lane].parameters(), models["baseline_a"].parameters(), strict=True):
                    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
                    for key in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(opts[lane].state[actual][key],
                                                   opts["baseline_a"].state[baseline][key], rtol=0, atol=0)


def test_runner_rejects_bad_seed_or_label_before_gpu_or_filesystem():
    import subprocess

    script = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0/run_multilane_once.sh"
    assert subprocess.run(["bash", str(script)], capture_output=True).returncode == 64
    assert subprocess.run(["bash", str(script), "-1", "test"], capture_output=True).returncode == 64
    assert subprocess.run(["bash", str(script), "7", "../escape"], capture_output=True).returncode == 64
