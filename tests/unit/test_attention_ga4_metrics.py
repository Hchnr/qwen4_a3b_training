import pytest
import torch

from tools.attention_ga4_gate.metrics import reconstruct_fp32_master, tensor_statistics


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


def test_fp32_master_reconstruction_recovers_every_low_word():
    high = torch.tensor([0x3F80, 0x3F81, 0xBF80, 0xBF81], dtype=torch.int32)[:, None]
    low = torch.arange(65536, dtype=torch.int32)[None, :]
    expected_bits = (high << 16) | low
    stored = (high + (low >> 15)).to(torch.int16).view(torch.bfloat16)
    remainder = low.expand_as(expected_bits).to(torch.int16)
    assert torch.equal(reconstruct_fp32_master(stored, remainder).view(torch.int32), expected_bits)


def test_master_reconstruction_fails_closed_for_wrong_dtype():
    with pytest.raises(ValueError):
        reconstruct_fp32_master(torch.ones(2), torch.zeros(2, dtype=torch.int16))
