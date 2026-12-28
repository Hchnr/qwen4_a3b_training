"""Verify exact TE remainder reconstruction and diagnostic state guards."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def adam_state(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "tools/vision_bda_graph_gate"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("vision_bda_adam_state", directory / "adam_state.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_te_master_reconstruction_recovers_all_low_words(adam_state):
    high = torch.tensor([0x3F80, 0x3F81, 0xBF80, 0xBF81], dtype=torch.int32)[:, None]
    low = torch.arange(65536, dtype=torch.int32)[None, :]
    expected_bits = (high << 16) | low
    weights = (high + (low >> 15)).to(torch.int16).view(torch.bfloat16)
    remainder = low.to(torch.int16).expand_as(weights)
    actual = adam_state.reconstruct_master(weights, remainder)
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected_bits)


def test_adam_state_checks_keys_dtype_and_shapes(adam_state):
    weight = torch.ones(2, dtype=torch.bfloat16)
    remainder = torch.zeros(2, dtype=torch.int16)
    state = {"master_param": remainder, "exp_avg": torch.zeros(2), "exp_avg_sq": torch.zeros(2)}
    result = adam_state.read_adam_state(weight, state)
    assert result.keys() == {"master_fp32", "exp_avg_fp32", "exp_avg_sq_fp32", "weight_bf16"}
    assert torch.equal(result["master_fp32"], weight.float())
    with pytest.raises(ValueError, match="missing TE Adam state"):
        adam_state.read_adam_state(weight, {})
    with pytest.raises(ValueError, match="moments must be FP32"):
        adam_state.read_adam_state(weight, state | {"exp_avg": torch.zeros(2, dtype=torch.bfloat16)})
    with pytest.raises(ValueError, match="local BF16 weight shards"):
        adam_state.read_adam_state(weight, state | {"exp_avg_sq": torch.zeros(3)})
    with pytest.raises(ValueError, match="BF16 weight and int16 remainder"):
        adam_state.reconstruct_master(weight.float(), remainder)
