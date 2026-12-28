"""Exercise diagnostic boundaries without CUDA or numerical PASS decisions."""

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def gate(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "tools/vision_bda_graph_gate"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("vision_bda_fsdp_gate", directory / "fsdp_adam_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_read_gradient_distinguishes_ga_resident_and_final_shard(gate):
    unsharded = torch.nn.Parameter(torch.ones(2))
    sharded = torch.nn.Parameter(torch.ones(1))
    unsharded.grad = torch.tensor([1., 2.])
    sharded.grad = torch.tensor([3.])
    fp = SimpleNamespace(unsharded_accumulated_grad=None, unsharded_param=unsharded, sharded_param=sharded)
    grad, stage = gate.read_fsdp_gradient(fp, final_microbatch=False)
    assert torch.equal(grad, unsharded.grad) and stage == "unreduced_resident"
    grad, stage = gate.read_fsdp_gradient(fp, final_microbatch=True)
    assert torch.equal(grad, sharded.grad) and stage == "reduced_shard"
    fp.unsharded_accumulated_grad = torch.ones(2)
    with pytest.raises(RuntimeError, match="ambiguous"):
        gate.read_fsdp_gradient(fp, final_microbatch=False)
    unsharded.grad = None
    assert torch.equal(gate.read_fsdp_gradient(fp, final_microbatch=False)[0], torch.ones(2))
    fp.unsharded_accumulated_grad = None
    with pytest.raises(RuntimeError, match="missing"):
        gate.read_fsdp_gradient(fp, final_microbatch=False)


def test_adam_decay_groups_and_frozen_parameter_guard(gate):
    matrix = torch.nn.Parameter(torch.ones(3, 2))
    bias = torch.nn.Parameter(torch.ones(3))
    groups = gate.weight_decay_groups([("linear.weight", matrix), ("linear.bias", bias)])
    assert groups[0]["params"] == [matrix] and groups[0]["weight_decay"] == 0.1
    assert groups[1]["params"] == [bias] and groups[1]["weight_decay"] == 0
    with pytest.raises(ValueError, match="frozen"):
        gate.weight_decay_groups([("frozen", torch.nn.Parameter(torch.ones(1), requires_grad=False))])


def test_every_tensor_and_both_comparisons_are_recorded_without_pass(gate):
    stream = io.StringIO()
    bundles = {lane: {"one": torch.tensor([0.]), "two": torch.tensor([1.])} for lane in gate.LANES}
    bundles["candidate"]["two"] = torch.tensor([float("nan")])
    gate._write_comparisons(stream, rank=1, step=2, slot=3, category="test", bundles=bundles)
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(records) == 4
    assert {(r["trial"], r["reference"]) for r in records} == {
        ("baseline_b", "baseline_a"), ("candidate", "baseline_a")}
    assert records[-1]["metrics"]["actual_nonfinite"]["nan"] == 1
    assert all("pass" not in r for r in records)
    del bundles["candidate"]["one"]
    with pytest.raises(RuntimeError, match="names differ"):
        gate._write_comparisons(stream, rank=0, step=0, slot=0, category="test", bundles=bundles)
