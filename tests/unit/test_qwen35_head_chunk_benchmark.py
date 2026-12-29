"""CPU checks for the head chunk diagnostic's provenance and numerical reference."""

import pytest
import torch
from torch.nn import functional as F

from tools import benchmark_qwen35_head_chunks as gate


def test_fixture_requires_the_original_label_and_mask_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_ROWS", 6)
    labels = torch.tensor([[0, 1, 2, 3, -100, 2]])
    mask = torch.tensor([[0, 1, 0, 1, 0, 1]], dtype=torch.float32)
    packs = [dict(rank=r, slot=s, labels=labels, mask=mask, labels_hash=gate.fixture_hash(labels),
                  mask_hash=gate.fixture_hash(mask), num_supervised=3) for r, s in ((0, 0), (1, 3))]
    path = tmp_path / "fixture.pt"
    torch.save(dict(iteration=5, packs=packs), path)
    result = list(gate.load_fixture(path))
    assert [(item[0]["rank"], item[0]["slot"]) for item in result] == [(0, 0), (1, 3)]
    packs[1]["mask"] = mask.flip(-1)
    torch.save(dict(iteration=5, packs=packs), path)
    with pytest.raises(ValueError, match="Invalid verified Action58 pack"):
        list(gate.load_fixture(path))


def test_fp32_sampled_reference_computes_full_denominator_and_mask(monkeypatch):
    monkeypatch.setattr(gate, "_ROWS", 17)
    monkeypatch.setattr(gate, "_HIDDEN", 16)
    monkeypatch.setattr(gate, "_VOCAB", 32)
    g = torch.Generator().manual_seed(81)
    x = torch.randn(17, 16, generator=g).bfloat16()
    w = torch.randn(32, 16, generator=g).bfloat16()
    labels = torch.arange(17)
    labels[1] = -100
    mask = torch.linspace(0, 1, 17)
    upstream = torch.tensor(-0.5)
    actual = gate.fp32_reference(x, w, labels, mask, upstream)
    sample_rows, sample_vocab, (rows, scalar, dx, dw) = actual

    a, b = x.float().requires_grad_(), w.float().requires_grad_()
    expected_rows = F.cross_entropy(F.linear(a, b), labels, reduction="none")
    expected = expected_rows @ mask
    gx, gw = torch.autograd.grad(expected, (a, b), upstream)
    assert (mask[sample_rows] != 0).any() and dx.count_nonzero()
    for got, ref in ((rows, expected_rows), (scalar, expected), (dx, gx[sample_rows]), (dw, gw[sample_vocab])):
        torch.testing.assert_close(got, ref)


def test_full_metrics_log_native_noise_including_signed_zero():
    base = torch.tensor([0.0, 1.0, 3.0]).bfloat16()
    copy = base.clone()
    copy[0] = -0.0
    stats = gate.metrics(copy, base, block_size=2)
    assert stats["different_bytes"] == 1 and stats["relative_l2"] == stats["max_abs"] == 0
    native = {name: stats for name in gate._NAMES}
    suspect = dict(native, dW=dict(stats, relative_l2=0.009, max_abs=0.04))
    assert gate.acceptable(native, fraction=0.1)
    assert not gate.acceptable(suspect)
