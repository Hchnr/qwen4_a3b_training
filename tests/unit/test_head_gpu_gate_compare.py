import importlib.util
from pathlib import Path
import pytest
import torch


def gate():
    path=Path(__file__).resolve().parents[2]/'tools/head_residency_gate/gpu_gate.py'
    spec=importlib.util.spec_from_file_location('head_resident_gpu_gate',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def test_full_coordinate_comparator_and_negative_controls():
    compare=gate().compare
    x=torch.tensor([1.,2.,3.])
    assert compare(x,x)['pass']
    assert not compare(torch.zeros_like(x),x)['pass']
    m=compare(x+1,x)
    assert m['max_abs']==1 and m['relative_l2']==pytest.approx((3/14)**.5)
    assert not compare(torch.tensor([float('nan'),2.,3.]),x)['pass']
    with pytest.raises(ValueError,match='shape/dtype'):compare(x[:1],x)
    with pytest.raises(ValueError,match='shape/dtype'):compare(x.double(),x)
