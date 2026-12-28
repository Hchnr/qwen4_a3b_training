"""Diagnostic metric behavior; no numerical threshold or PASS assignment."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def metrics():
    path = Path(__file__).resolve().parents[2] / "tools/vision_bda_graph_gate/metrics.py"
    spec = importlib.util.spec_from_file_location("vision_bda_adam_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_finite_error_metrics(metrics):
    result = metrics.compare_tensor(torch.tensor([3.0, 4.0]), torch.tensor([3.0, 5.0]))
    assert result["max_abs"] == 1.0 and result["relative_l2"] == 0.2
    assert result["reference_l2"] == 5.0 and result["error_l2"] == 1.0
    assert result["reference_nonfinite"] == {"nan": 0, "posinf": 0, "neginf": 0}


def test_zero_reference_and_empty_shard_are_explicit(metrics):
    assert metrics.compare_tensor(torch.zeros(2), torch.zeros(2))["relative_l2"] == 0.0
    changed = metrics.compare_tensor(torch.zeros(2), torch.tensor([1.0, 0.0]))
    assert changed["zero_reference"] and changed["relative_l2"] is None and changed["max_abs"] == 1.0
    empty = metrics.compare_tensor(torch.empty(0), torch.empty(0))
    assert empty["numel"] == 0 and empty["relative_l2"] == 0.0 and empty["max_abs"] == 0.0


def test_nonfinite_counts_do_not_mask_failure(metrics):
    result = metrics.compare_tensor(torch.tensor([float("nan"), float("inf"), 0]),
                                    torch.tensor([float("-inf"), 1, float("nan")]))
    assert result["reference_nonfinite"] == {"nan": 1, "posinf": 1, "neginf": 0}
    assert result["actual_nonfinite"] == {"nan": 1, "posinf": 0, "neginf": 1}
    assert result["max_abs"] is None and result["relative_l2"] is None


def test_shape_mismatch_is_not_silently_broadcast(metrics):
    with pytest.raises(ValueError, match="equal local shapes"):
        metrics.compare_tensor(torch.ones(2), torch.ones(1))
