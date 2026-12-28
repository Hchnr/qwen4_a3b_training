"""Quantized-update diagnostics must not change the numerical gate."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def gate(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "tools/vision_bda_graph_gate"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("qwen35_vision_bda_gate", directory / "gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quantized_delta_diagnostics_report_masks_without_changing_comparison(gate):
    expected = torch.tensor([0, 1, -2], dtype=torch.float32)
    actual = torch.tensor([1, 0, -2], dtype=torch.float32)
    stats = gate.delta_diagnostics(actual, expected)
    assert stats["elements"] == 3 and stats["different"] == 2
    assert stats["expected_zero_actual_nonzero"] == 1
    assert stats["expected_nonzero_actual_zero"] == 1
    assert stats["max_abs_difference"] == 1.0
    with pytest.raises(AssertionError, match="rel_l2"):
        gate.compare({"weight": actual}, {"weight": expected})


def test_bf16_rounding_can_amplify_a_small_gradient_difference_in_update_delta(gate):
    initial = torch.tensor([1.0], dtype=torch.bfloat16)
    expected_grad = torch.tensor([0.196])
    actual_grad = torch.tensor([0.195])
    assert float((expected_grad - actual_grad).abs() / expected_grad) < 0.006
    expected = (initial.float() - 0.01 * expected_grad).to(torch.bfloat16)
    actual = (initial.float() - 0.01 * actual_grad).to(torch.bfloat16)
    expected_delta = expected.float() - initial.float()
    actual_delta = actual.float() - initial.float()
    assert torch.count_nonzero(expected_delta) == 1 and torch.count_nonzero(actual_delta) == 0
    # Full-parameter comparison passes the existing threshold; the update
    # delta still fails it. No tolerance is changed or result reclassified.
    gate.compare({"bias": actual}, {"bias": expected})
    with pytest.raises(AssertionError, match="rel_l2"):
        gate.compare({"bias": actual_delta}, {"bias": expected_delta})
    stats = gate.delta_diagnostics(actual_delta, expected_delta)
    assert stats["expected_nonzero_actual_zero"] == 1


def test_delta_diagnostics_rejects_incompatible_shapes(gate):
    with pytest.raises(ValueError, match="shapes"):
        gate.delta_diagnostics(torch.ones(1), torch.ones(2))
