import pytest
import torch

from tools.attention_ga4_gate.metrics import tensor_statistics


def test_bf16_statistics_include_numeric_bit_and_ulp_differences():
    reference = torch.tensor([1.0, -1.0, 0.0, -0.0], dtype=torch.bfloat16)
    actual = torch.tensor([1.0078125, -0.99609375, -0.0, 0.0], dtype=torch.bfloat16)
    data = tensor_statistics(actual, reference)
    assert data["elements"] == 4
    assert data["different_values"] == 2
    assert data["different_bits"] == 4
    assert data["max_bf16_ulp"] == 1
    assert data["max_abs"] == 0.0078125
    assert data["relative_l2"] > 0


def test_nonfinite_is_reported_and_never_accepted_as_equal():
    data = tensor_statistics(torch.tensor([float("nan")]), torch.tensor([1.0]))
    assert data["nonfinite_actual"] == 1 and data["nonfinite_reference"] == 0
    assert "relative_l2" not in data


def test_remainder_words_are_reported_as_bits_not_float_errors():
    data = tensor_statistics(torch.tensor([-32768, 1], dtype=torch.int16),
                             torch.tensor([0, 1], dtype=torch.int16))
    assert data["different_values"] == data["different_bits"] == 1
    assert "relative_l2" not in data and "max_bf16_ulp" not in data


def test_shape_or_dtype_mismatch_raises():
    with pytest.raises(ValueError):
        tensor_statistics(torch.ones(2), torch.ones(2, dtype=torch.bfloat16))
