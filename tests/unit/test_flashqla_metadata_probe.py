import json
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.flashqla_metadata_probe import MetadataProbe, _entries_cell


def _same(a, b):
    return a is b or type(a) is type(b) and isinstance(a, (int, float, bool, str, bytes, type(None))) and a == b


def _fake_tensor_cache(fn):
    cache_entries = []
    def wrapper(*args, **kwargs):
        nonlocal cache_entries
        for i, (old_args, old_kwargs, result, static) in enumerate(cache_entries):
            if (len(old_args) == len(args) and len(old_kwargs) == len(kwargs)
                and all(_same(a, b) for a, b in zip(args, old_args))
                and all(k in old_kwargs and _same(v, old_kwargs[k]) for k, v in kwargs.items())):
                entry = cache_entries.pop(i)
                cache_entries.append(entry)
                return result
        result = fn(*args, **kwargs)
        if len(cache_entries) >= 4:
            cache_entries.pop(0)
        cache_entries.append((args, kwargs, result, False))
        return result
    return wrapper


def _index():
    return SimpleNamespace(_same_key=_same,
        _fallback_prepare_chunk_indices=_fake_tensor_cache(lambda t, chunk: (id(t), chunk)),
        _fallback_prepare_chunk_offsets=_fake_tensor_cache(lambda t, chunk: (id(t), chunk)))


def _packed(t):
    return SimpleNamespace(cu_seqlens_q=t, cu_seqlens_kv=t,
                           cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None)


def test_counts_scope_ga4_and_recompute(tmp_path):
    index = _index()
    recompute = [False]
    probe = MetadataProbe(index, 3, tmp_path, lambda: recompute[0])
    try:
        probe.begin_step(5)
        live_offsets = []
        for micro in range(4):
            offsets = torch.tensor([0, 80, 128], dtype=torch.int32)
            live_offsets.append(offsets)
            probe.begin_microbatch(_packed(offsets))
            for is_replay in (False, True):
                recompute[0] = is_replay
                for _ in range(24):
                    probe.gdn(offsets)
                    index._fallback_prepare_chunk_indices(offsets, 64)
                    index._fallback_prepare_chunk_offsets(offsets, 64)
        probe.end_step(5)
        record = json.loads((tmp_path / 'rank-3.jsonl').read_text())
        assert record['rank'] == 3 and record['step'] == 5
        assert len(record['microbatches']) == 4
        assert all((x['expected_offset_objects'], x['gdn_forward'], x['gdn_recompute'],
                    x['gdn_unknown'], x['version_mismatch']) == (1, 24, 24, 0, 0)
                   for x in record['microbatches'])
        assert record['cache_call_totals'] == {
            '_fallback_prepare_chunk_indices:hit': 188, '_fallback_prepare_chunk_indices:miss': 4,
            '_fallback_prepare_chunk_offsets:hit': 188, '_fallback_prepare_chunk_offsets:miss': 4}
    finally:
        probe.close()
    # The original native functions were restored, not left monkey-patched.
    assert callable(index._fallback_prepare_chunk_indices)


def test_cache_eviction_version_and_unknown_objects(tmp_path):
    index = _index()
    probe = MetadataProbe(index, 0, tmp_path, lambda: False)
    try:
        probe.begin_step(1)
        tensors = [torch.tensor([0, 65, 128], dtype=torch.int32) for _ in range(5)]
        for t in tensors:
            probe.begin_microbatch(_packed(t))
            index._fallback_prepare_chunk_offsets(t, 64)
        index._fallback_prepare_chunk_offsets(tensors[0], 64)  # fifth object evicts first
        tensors[0][1] += 1
        probe.gdn(tensors[0])
        probe.gdn(torch.tensor([0, 65, 128]))
        probe.end_step(1)
        result = json.loads((tmp_path / 'rank-0.jsonl').read_text())
        assert result['cache_call_totals']['_fallback_prepare_chunk_offsets:miss'] == 6
        assert result['microbatches'][0]['version_mismatch'] == 1
        assert result['microbatches'][-1]['gdn_unknown'] == 1
    finally:
        probe.close()


def test_fails_closed_for_unknown_cache(tmp_path):
    index = _index()
    index._fallback_prepare_chunk_offsets = lambda *_: None
    with pytest.raises(RuntimeError, match='Unrecognized FlashQLA'):
        MetadataProbe(index, 0, tmp_path, lambda: False)


def test_real_snapshot_packing_identity_on_cpu(monkeypatch):
    import importlib
    import os
    from pathlib import Path
    import sys
    from types import ModuleType

    snapshot = os.environ.get('QWEN35_METADATA_SNAPSHOT_DIR')
    if not snapshot:
        pytest.skip('explicit existing fixed-snapshot path')
    for name in ('megatron', 'megatron.core'):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    module = ModuleType('megatron.core.packed_seq_params')
    class Packed:
        cu_seqlens_q_padded = cu_seqlens_kv_padded = None
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    module.PackedSeqParams = Packed
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # Keep the test independent of any previous megatron import in the process.
    monkeypatch.delitem(sys.modules, 'qwen_sft.megatron.packing', raising=False)
    monkeypatch.delitem(sys.modules, 'qwen_sft.megatron.packed_gdn', raising=False)
    packing = importlib.import_module('qwen_sft.megatron.packing')
    gdn = importlib.import_module('qwen_sft.megatron.packed_gdn')
    observed = {}
    for path in sorted(Path(snapshot).glob('dp_rank_*.jsonl')):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['iteration'] != 5:
                    continue
                key = (row['execution_rank'], row['execution_microbatch'])
                assert key not in observed
                lengths = tuple(row['segment_lengths'])
                assert sum(lengths) == row['physical_sequence_length'] == 16128
                ids = torch.zeros((1, 16128), dtype=torch.int32)
                packed = packing.action58_packed_seq_params(ids, lengths, retain_host_offsets=True)
                q = packed.cu_seqlens_q
                assert q is packed.cu_seqlens_kv and q.is_contiguous()
                assert packing.action58_cpu_offsets(q).total_tokens == 16128
                def unexpected(*_args, **_kwargs):
                    raise AssertionError('CPU offsets fell back to native')
                assert gdn._resolve_packed_offsets(unexpected, None, q, 16128, 'q') is q
                observed[key] = lengths
    assert set(observed) == {(rank, micro) for rank in range(8) for micro in range(4)}


def test_pinned_real_tensor_cache_closure_on_cpu(tmp_path, monkeypatch):
    import ast
    import functools
    import os
    from pathlib import Path
    from typing import Any, Callable
    source = os.environ.get('QWEN35_FLASHQLA_INDEX_SOURCE')
    if not source:
        pytest.skip('explicit pinned FlashQLA source')
    tree = ast.parse(Path(source).read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in ('_same_key', 'tensor_cache')]
    assert [node.name for node in nodes] == ['_same_key', 'tensor_cache']
    ns = {'functools': functools, 'torch': torch, 'Callable': Callable, 'Any': Any,
          '_KEY_VALUE_TYPES': (int, float, bool, str, bytes, type(None))}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), source, 'exec'), ns)
    index = SimpleNamespace(_same_key=ns['_same_key'],
        _fallback_prepare_chunk_indices=ns['tensor_cache'](lambda t, chunk: (id(t), chunk)),
        _fallback_prepare_chunk_offsets=ns['tensor_cache'](lambda t, chunk: (id(t), chunk)))
    probe = MetadataProbe(index, 4, tmp_path, lambda: False)
    try:
        probe.begin_step(5)
        objects = [torch.tensor([0, 80, 128], dtype=torch.int32) for _ in range(5)]
        for tensor in objects:
            probe.begin_microbatch(_packed(tensor))
            for _ in range(2):
                index._fallback_prepare_chunk_offsets(tensor, 64)
        index._fallback_prepare_chunk_offsets(objects[0], 64)
        probe.end_step(5)
        counts = json.loads((tmp_path / 'rank-4.jsonl').read_text())['cache_call_totals']
        assert counts == {'_fallback_prepare_chunk_offsets:hit': 5,
                          '_fallback_prepare_chunk_offsets:miss': 6}
    finally:
        probe.close()
