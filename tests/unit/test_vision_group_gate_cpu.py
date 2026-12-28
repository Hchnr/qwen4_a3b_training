"""CPU checks for data slicing/comparison in the real-weights GPU diagnostic."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch


def _load_gate(monkeypatch):
    root = Path(__file__).resolve().parents[2] / "tools" / "vision_group_recompute_gate"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("vision_group_gate", root / "gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_image_layouts_preserve_full_frames_and_order(monkeypatch):
    gate = _load_gate(monkeypatch)
    pixels = torch.arange(12 * 3, dtype=torch.float32).reshape(12, 3)
    grid = torch.tensor([[1, 2, 2], [1, 2, 4]], dtype=torch.int64)
    a, b, ab, ba = gate._extract_images(pixels, grid)
    assert torch.equal(a[0], pixels[:4]) and torch.equal(b[0], pixels[4:])
    assert torch.equal(ab[0], pixels) and torch.equal(ab[1], grid)
    assert torch.equal(ba[0], torch.cat((pixels[4:], pixels[:4])))
    assert torch.equal(ba[1], grid.flip(0))
    with pytest.raises(ValueError, match="cover"):
        gate._extract_images(pixels, torch.tensor([[1, 2, 2], [1, 2, 2]]))
    with pytest.raises(ValueError, match="nonpositive"):
        gate._extract_images(pixels, torch.tensor([[1, 0, 2]]))


def test_full_pack_mode_keeps_all_18_frames_for_each_layout(monkeypatch):
    gate = _load_gate(monkeypatch)
    grid = torch.tensor([[1, 28, 34], [1, 32, 30], [1, 24, 42]] * 6)
    pixels = torch.arange(17520, dtype=torch.float32).reshape(-1, 1)
    full, rotated1, rotated2, reversed_order = gate._extract_images(pixels, grid, 'full')
    assert torch.equal(full[0], pixels) and torch.equal(full[1], grid)
    for data, geometry in (full, rotated1, rotated2, reversed_order):
        assert data.shape == pixels.shape and geometry.shape == grid.shape
        assert torch.equal(data.sort(dim=0).values, pixels)
    with pytest.raises(ValueError, match="18-image"):
        gate._extract_images(pixels[:1912], grid[:2], 'full')


def test_comparison_reports_finite_error_and_fails_closed(monkeypatch):
    gate = _load_gate(monkeypatch)
    base = torch.tensor([1.0, 2.0])
    assert gate._compare(base, base)["within_1p5pct_plus_1e-8_rms"]
    assert not gate._compare(base, base + 1)["within_1p5pct_plus_1e-8_rms"]
    nonfinite = gate._compare(base, torch.tensor([float("nan"), 1.0]))
    assert nonfinite["candidate_nonfinite"] == 1 and not nonfinite["within_1p5pct_plus_1e-8_rms"]
    with pytest.raises(ValueError, match="shape or dtype"):
        gate._compare(base, base.double())
