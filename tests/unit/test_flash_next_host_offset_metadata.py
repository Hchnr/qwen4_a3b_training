import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch


@pytest.fixture
def packing(monkeypatch):
    fake = ModuleType('megatron.core.packed_seq_params')
    class PackedSeqParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    fake.PackedSeqParams = PackedSeqParams
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    name = '_flash_next_packing_standalone'
    path = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/packing.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_marked_metadata_is_opt_in_and_tracks_exact_object(packing, monkeypatch):
    ids = torch.zeros((1, 9), dtype=torch.long)
    plain = packing.action58_packed_seq_params(ids, (4, 3, 2))
    assert packing.action58_validation_offsets(plain.cu_seqlens_q) is None
    marked = packing.action58_packed_seq_params(ids, (4, 3, 2), retain_validation_offsets=True)
    tensor = marked.cu_seqlens_q
    assert tensor is marked.cu_seqlens_kv
    assert packing.action58_validation_offsets(tensor).offsets == (0, 4, 7, 9)
    alias = tensor.view_as(tensor)
    alias._action58_validation_offsets = tensor._action58_validation_offsets
    with pytest.raises(ValueError, match='stale'):
        packing.action58_validation_offsets(alias)
    tensor[1] += 1
    with pytest.raises(ValueError, match='stale'):
        packing.action58_validation_offsets(tensor)
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
    assert packing.action58_validation_offsets(tensor) is None


def test_host_offset_metadata_rejects_non_boolean_and_inference_mode(packing):
    ids = torch.zeros((1, 2), dtype=torch.long)
    with pytest.raises(ValueError, match='boolean'):
        packing.action58_packed_seq_params(ids, (1, 1), retain_validation_offsets=1)
    with torch.inference_mode(), pytest.raises(ValueError, match='versioned'):
        packing.action58_packed_seq_params(ids, (1, 1), retain_validation_offsets=True)


def test_real_packed_length_function_checks_marked_and_duplicate_offsets(packing, monkeypatch):
    # Load the actual function without importing the large pinned Megatron tree.
    path = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/flash_next/vl_model.py'
    parsed = ast.parse(path.read_text())
    node = next(item for item in parsed.body if isinstance(item, ast.FunctionDef) and item.name == '_packed_lengths')
    code = compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec')
    namespace = {'torch': torch, 'os': os}
    exec(code, namespace)
    check = namespace['_packed_lengths']
    monkeypatch.setitem(sys.modules, 'qwen_sft.megatron.packing', packing)
    monkeypatch.delenv('QWEN_FLASH_DEDUP_OFFSET_VALIDATION', raising=False)
    ids = torch.zeros((1, 9), dtype=torch.long)
    p = packing.action58_packed_seq_params(ids, (4, 3, 2))
    p.cu_seqlens_q_padded = p.cu_seqlens_kv_padded = None
    meta = {'segment_lengths': (4, 3, 2), 'valid_lengths': (4, 3, 0)}
    original = torch.Tensor.cpu
    calls = []
    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'cpu', counted)
    assert check(meta, p, 9) == ((4, 3, 2), (4, 3, 0))
    assert len(calls) == 2
    calls.clear()
    monkeypatch.setenv('QWEN_FLASH_DEDUP_OFFSET_VALIDATION', '1')
    assert check(meta, p, 9) == ((4, 3, 2), (4, 3, 0))
    assert len(calls) == 1
    calls.clear()
    p.cu_seqlens_kv = p.cu_seqlens_q.clone()
    assert check(meta, p, 9) == ((4, 3, 2), (4, 3, 0))
    assert len(calls) == 2
    p.cu_seqlens_kv[1] += 1
    with pytest.raises(ValueError, match='packed offsets'):
        check(meta, p, 9)
    calls.clear()
    opt = packing.action58_packed_seq_params(ids, (4, 3, 2), retain_validation_offsets=True)
    opt.cu_seqlens_q_padded = opt.cu_seqlens_kv_padded = None
    monkeypatch.setenv('QWEN_FLASH_DEDUP_OFFSET_VALIDATION', '0')
    assert check(meta, opt, 9) == ((4, 3, 2), (4, 3, 0))
    assert not calls
    opt.cu_seqlens_q[1] += 1
    with pytest.raises(ValueError, match='stale'):
        check(meta, opt, 9)
