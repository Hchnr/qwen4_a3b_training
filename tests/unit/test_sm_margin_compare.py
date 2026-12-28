import importlib.util
from pathlib import Path

import pytest
import torch

PATH = Path(__file__).resolve().parents[2] / 'tools/sm_margin_gate/compare.py'
spec = importlib.util.spec_from_file_location('sm_margin_compare', PATH)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def save(path, tensor):
    torch.save(tensor, path)


def test_exact_and_different(tmp_path):
    a, b = tmp_path / 'a.pt', tmp_path / 'b.pt'
    save(a, torch.tensor([1, 2], dtype=torch.bfloat16))
    save(b, torch.tensor([1, 2], dtype=torch.bfloat16))
    assert gate.compare_file(a, b)['different_elements'] == 0
    save(b, torch.tensor([1, 3], dtype=torch.bfloat16))
    result = gate.compare_file(a, b)
    assert result['different_elements'] == 1
    assert result['max_abs'] == 1
    assert result['relative_l2'] == pytest.approx(1 / 5 ** .5)


def test_nonfinite_and_shape_fail_closed(tmp_path):
    a, b = tmp_path / 'a.pt', tmp_path / 'b.pt'
    save(a, torch.tensor([float('nan')]))
    save(b, torch.tensor([float('nan')]))
    with pytest.raises(ValueError, match='non-finite'):
        gate.compare_file(a, b)
    save(a, torch.tensor([1.]))
    save(b, torch.tensor([1., 2.]))
    with pytest.raises(ValueError, match='shape or dtype'):
        gate.compare_file(a, b)
    save(b, torch.tensor([1.]))
    with pytest.raises(ValueError, match='unexpected tensor shape'):
        gate.compare_file(a, b, ((2,), torch.float32))


def test_expected_inventory():
    assert len(gate.expected_names()) == 120
    assert gate.expected_tensor('gdn_in-s0-m0-output.pt') == ((16128, 12352), torch.bfloat16)
    assert gate.expected_tensor('ffn_down-s2-master.pt') == ((2048, 12288), torch.float32)
    assert gate.expected_tensor('ffn_up-s1-weight-grad.pt') == ((12288, 4096), torch.bfloat16)
