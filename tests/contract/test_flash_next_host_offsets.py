from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip('megatron.core')
from qwen_sft.megatron.flash_next.vl_model import _packed_lengths
from qwen_sft.megatron.packing import action58_packed_seq_params, action58_validation_offsets


def packed(*, recorded=False):
    return action58_packed_seq_params(torch.zeros((1, 9), dtype=torch.long), (4, 3, 2),
                                      retain_validation_offsets=recorded)


def call(obj, lengths=(4, 3, 2)):
    return _packed_lengths({'segment_lengths': lengths, 'valid_lengths': (4, 3, 0)}, obj, 9)


def test_default_is_unmarked_and_validates_actual_tensor():
    obj = packed()
    assert action58_validation_offsets(obj.cu_seqlens_q) is None
    assert call(obj) == ((4, 3, 2), (4, 3, 0))
    obj.cu_seqlens_q[1] = 3
    with pytest.raises(ValueError, match='packed offsets'):
        call(obj)


def test_opt_in_reuses_constructor_offsets_without_cpu_read(monkeypatch):
    obj = packed(recorded=True)
    meta = action58_validation_offsets(obj.cu_seqlens_q)
    assert meta.offsets == (0, 4, 7, 9) and meta.total_tokens == 9
    def refuse_cpu(_self, *args, **kwargs):
        pytest.fail('trusted path unexpectedly used Tensor.cpu()')
    monkeypatch.setattr(torch.Tensor, 'cpu', refuse_cpu)
    assert call(obj) == ((4, 3, 2), (4, 3, 0))
    with pytest.raises(ValueError, match='packed offsets'):
        call(obj, lengths=(4, 4, 1))


@pytest.mark.parametrize('kind', ['mutated', 'spoofed_identity', 'pointer', 'malformed', 'total'])
def test_stale_or_inconsistent_marked_tensor_is_rejected(kind):
    obj = packed(recorded=True)
    offset = obj.cu_seqlens_q
    meta = offset._action58_validation_offsets
    if kind == 'mutated':
        offset[1] += 1
    elif kind == 'spoofed_identity':
        alias = offset.view_as(offset)
        alias._action58_validation_offsets = meta
        obj.cu_seqlens_q = alias
    elif kind == 'pointer':
        offset._action58_validation_offsets = replace(meta, data_ptr=meta.data_ptr + 1)
    elif kind == 'total':
        offset._action58_validation_offsets = replace(meta, total_tokens=10)
    else:
        offset._action58_validation_offsets = object()
    with pytest.raises(ValueError, match='stale|malformed|packed offsets'):
        call(obj)


def test_unmarked_foreign_tensor_still_uses_original_validation():
    obj = packed(recorded=True)
    obj.cu_seqlens_q = obj.cu_seqlens_q.clone()
    assert action58_validation_offsets(obj.cu_seqlens_q) is None
    assert call(obj) == ((4, 3, 2), (4, 3, 0))
    obj.cu_seqlens_q[1] = 3
    with pytest.raises(ValueError, match='packed offsets'):
        call(obj)


def test_dedup_keeps_first_device_read_and_only_reuses_identical_object(monkeypatch):
    obj = packed()
    assert obj.cu_seqlens_q is obj.cu_seqlens_kv
    original = torch.Tensor.cpu
    reads = []
    def counted(tensor, *args, **kwargs):
        reads.append(1)
        return original(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'cpu', counted)
    monkeypatch.delenv('QWEN_FLASH_DEDUP_OFFSET_VALIDATION', raising=False)
    assert call(obj) == ((4, 3, 2), (4, 3, 0))
    assert len(reads) == 2
    reads.clear()
    monkeypatch.setenv('QWEN_FLASH_DEDUP_OFFSET_VALIDATION', '1')
    assert call(obj) == ((4, 3, 2), (4, 3, 0))
    assert len(reads) == 1
    reads.clear()
    obj.cu_seqlens_kv = obj.cu_seqlens_q.clone()
    assert call(obj) == ((4, 3, 2), (4, 3, 0))
    assert len(reads) == 2
    obj.cu_seqlens_kv[1] += 1
    with pytest.raises(ValueError, match='packed offsets'):
        call(obj)
