"""CPU contract for the opt-in VL host-offset path, without a Megatron install.

Extracts the real `_packed_lengths` function and loads the real packing module;
the minimal Megatron stub only replaces the PackedSeqParams container. These
tests do not claim CUDA/FSDP, graph-wide compilation, or performance coverage.
"""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import weakref

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def subject(monkeypatch):
    fake_megatron = types.ModuleType('megatron')
    fake_core = types.ModuleType('megatron.core')
    fake_packed = types.ModuleType('megatron.core.packed_seq_params')

    class PackedSeqParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.cu_seqlens_q_padded = None
            self.cu_seqlens_kv_padded = None
            self.local_cp_size = 1

    fake_packed.PackedSeqParams = PackedSeqParams
    monkeypatch.setitem(sys.modules, 'megatron', fake_megatron)
    monkeypatch.setitem(sys.modules, 'megatron.core', fake_core)
    monkeypatch.setitem(sys.modules, 'megatron.core.packed_seq_params', fake_packed)
    name = 'qwen_sft.megatron.packing'
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src/qwen_sft/megatron/packing.py')
    packing = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, packing)
    spec.loader.exec_module(packing)

    source = (ROOT / 'src/qwen_sft/megatron/flash_next/vl_model.py').read_text()
    tree = ast.parse(source)
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == '_packed_lengths')
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    scope = {}
    exec(compile(module, 'actual_vl_model_packed_lengths', 'exec'), scope)
    return packing, scope['_packed_lengths']


def create(packing, *, host=True):
    return packing.action58_packed_seq_params(torch.zeros((1, 13), dtype=torch.long), (4, 5, 4),
                                              retain_host_offsets=host)


def invoke(func, packed):
    return func({'segment_lengths': (4, 5, 4), 'valid_lengths': (4, 5, 3)}, packed, 13)


def count_cpu_calls(monkeypatch):
    counts = []
    native = torch.Tensor.cpu

    def spy(self, *args, **kwargs):
        counts.append(self)
        return native(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'cpu', spy)
    return counts


def test_default_still_uses_original_two_cpu_reads(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.delenv('QWEN_FLASH_HOST_OFFSETS', raising=False)
    packed = create(packing)
    assert not packing.flash_host_offsets_enabled()
    calls = count_cpu_calls(monkeypatch)
    assert invoke(validate, packed) == ((4, 5, 4), (4, 5, 3))
    assert len(calls) == 2


def test_host_metadata_uses_no_cpu_transfer_for_shared_offsets(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing)
    assert packed.cu_seqlens_q is packed.cu_seqlens_kv
    calls = count_cpu_calls(monkeypatch)
    assert invoke(validate, packed) == ((4, 5, 4), (4, 5, 3))
    assert not calls


def test_separate_offsets_are_independently_validated(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing)
    packed.cu_seqlens_kv = create(packing).cu_seqlens_q
    calls = count_cpu_calls(monkeypatch)
    invoke(validate, packed)
    assert not calls
    packed.cu_seqlens_kv = packed.cu_seqlens_kv.clone()
    invoke(validate, packed)
    assert len(calls) == 1
    packed.cu_seqlens_kv[1] += 1
    with pytest.raises(ValueError, match='packed offsets differ'):
        invoke(validate, packed)


def test_missing_and_foreign_metadata_strictly_fall_back(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing, host=False)
    calls = count_cpu_calls(monkeypatch)
    invoke(validate, packed)
    assert len(calls) == 2
    owner = create(packing).cu_seqlens_q
    foreign = owner.clone()
    foreign._action58_offsets = owner._action58_offsets
    assert packing.action58_cpu_offsets(foreign) is None
    packed.cu_seqlens_q = packed.cu_seqlens_kv = foreign
    invoke(validate, packed)
    assert len(calls) == 4


def test_malformed_metadata_falls_back(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing)
    offsets = packed.cu_seqlens_q
    offsets._action58_offsets = packing.Action58Offsets(
        cpu='not-a-tensor', total_tokens=13, version=offsets._version,
        cpu_version=0, owner_ref=weakref.ref(offsets))
    calls = count_cpu_calls(monkeypatch)
    invoke(validate, packed)
    assert len(calls) == 2


def test_tensor_and_cpu_mirror_mutations_invalidate_metadata(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing)
    offsets = packed.cu_seqlens_q
    meta = packing.action58_cpu_offsets(offsets)
    assert meta is not None
    meta.cpu[1] += 1
    assert packing.action58_cpu_offsets(offsets) is None
    calls = count_cpu_calls(monkeypatch)
    invoke(validate, packed)
    assert len(calls) == 2
    offsets[1] += 1
    with pytest.raises(ValueError, match='packed offsets differ'):
        invoke(validate, packed)


def test_invalid_offsets_and_metadata_remain_errors(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing)
    packed.cu_seqlens_q = None
    with pytest.raises(ValueError, match='packed offsets differ'):
        invoke(validate, packed)
    packed = create(packing)
    packed.cu_seqlens_q_padded = packed.cu_seqlens_q
    with pytest.raises(ValueError, match='unpadded CP1'):
        invoke(validate, packed)
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', 'true')
    with pytest.raises(ValueError, match='must be 0 or 1'):
        invoke(validate, create(packing))


def test_compilation_and_inference_keep_strict_fallback(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing)
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
    calls = count_cpu_calls(monkeypatch)
    invoke(validate, packed)
    assert len(calls) == 2
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: False)
    with torch.inference_mode():
        inference = create(packing)
    assert packing.action58_cpu_offsets(inference.cu_seqlens_q) is None
    invoke(validate, inference)
    assert len(calls) == 4


@pytest.mark.parametrize(('env', 'packed_gdn', 'expected'), [('0', False, False), ('1', False, True),
                                                            ('0', True, True)])
def test_real_forward_step_passes_retention_flag(subject, monkeypatch, env, packed_gdn, expected):
    packing, _ = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', env)
    source = (ROOT / 'src/qwen_sft/megatron/flash_next/forward_step.py').read_text()
    tree = ast.parse(source)
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'flash_next_forward_step')
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    scope = {}
    exec(compile(module, 'actual_flash_next_forward_step', 'exec'), scope)

    class Captured(Exception):
        pass

    def capture(_ids, _lengths, *, retain_host_offsets):
        assert retain_host_offsets is expected
        raise Captured

    monkeypatch.setattr(packing, 'action58_packed_seq_params', capture)
    batch = types.SimpleNamespace(input_ids=torch.zeros((1, 13), dtype=torch.long),
                                  labels=torch.zeros((1, 13), dtype=torch.long),
                                  lengths=types.SimpleNamespace(physical=12),
                                  segment_lengths=(4, 5, 4), position_ids=None)
    model = torch.nn.Linear(1, 1)
    buffer = types.SimpleNamespace(global_counts=object())
    with pytest.raises(Captured):
        scope['flash_next_forward_step'](iter([batch]), model, update_buffer=buffer,
                                        packed_gdn_metadata=packed_gdn)


def test_actual_cpu_torch_compile_smoke(subject, monkeypatch):
    packing, validate = subject
    monkeypatch.setenv('QWEN_FLASH_HOST_OFFSETS', '1')
    packed = create(packing)
    # Smoke only: Python checks may graph-break exactly as in the baseline.
    compiled = torch.compile(validate, backend='eager', fullgraph=False)
    assert invoke(compiled, packed) == invoke(validate, packed)


def test_existing_packed_gdn_helpers_keep_valid_and_modified_behavior(subject):
    packing, _ = subject
    spec = importlib.util.spec_from_file_location('qwen_sft.megatron.packed_gdn',
                                                 ROOT / 'src/qwen_sft/megatron/packed_gdn.py')
    gdn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gdn)
    offsets = create(packing).cu_seqlens_q
    metadata = packing.action58_cpu_offsets(offsets)
    sentinel = object()

    def native(*args, **kwargs):
        return sentinel

    assert gdn._resolve_packed_offsets(native, None, offsets, 13, 'cu_seqlens_q') is offsets
    assert gdn._fla_with_host_offsets(dict, cu_seqlens=offsets)['cu_seqlens_cpu'] is metadata.cpu
    offsets.add_(0)  # Content is equal, but its version is no longer trusted.
    assert gdn._resolve_packed_offsets(native, None, offsets, 13, 'cu_seqlens_q') is sentinel
    assert 'cu_seqlens_cpu' not in gdn._fla_with_host_offsets(dict, cu_seqlens=offsets)
