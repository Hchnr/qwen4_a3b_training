"""A proof is only a binding; actual live source comparison is mandatory."""
from types import SimpleNamespace
from pathlib import Path
import json
import os
import shutil

import pytest
import torch

pytest.importorskip('megatron.bridge')
from megatron.bridge import AutoBridge
from megatron.bridge.models.qwen.qwen4_exp.modeling import ep_ngram_embedding
from qwen_sft import train
from qwen_sft.megatron import fsdp
from qwen_sft.megatron.flash_next import checkpoint_verify, fresh_replay, ple_reader


@pytest.mark.parametrize('bad', [False, True])
def test_proof_never_bypasses_live_comparison(tmp_path, monkeypatch, bad):
    class Embedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = Embedding()

    model = Model()
    proof_path = tmp_path / 'proof.json'
    proof_path.write_text('{}')
    monkeypatch.setattr(train, '_verify_megatron', lambda: tmp_path)
    calls = []
    monkeypatch.setattr(fresh_replay.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(fresh_replay.dist, 'get_world_size', lambda: 16)
    monkeypatch.setattr(fresh_replay.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(fresh_replay.dist, 'all_gather_object', lambda out, value: out.__setitem__(slice(None), [value] * 16))
    monkeypatch.setattr(fresh_replay.dist, 'broadcast_object_list', lambda *_a, **_kw: None)
    def sync(error):
        if error is not None:
            raise error
    monkeypatch.setattr(fresh_replay.StreamedPLEQwen4Bridge, '_synchronize_preflight', staticmethod(sync))
    monkeypatch.setattr(fresh_replay, 'validate_proof_local', lambda *_a, **_kw: {'report_sha256': 'checked'})
    monkeypatch.setattr(fresh_replay, '_validate_replay_algorithm_binding', lambda _proof: None)
    monkeypatch.setattr(fresh_replay, 'validate_proof_shard', lambda proof, rank: calls.append('shard_hash'))
    monkeypatch.setattr(fresh_replay, '_audit_live_metadata', lambda checkpoint, proof: calls.append('metadata_audit'))
    monkeypatch.setattr(fsdp, 'load_unwrapped_init_checkpoint', lambda models, path: calls.append('load'))
    monkeypatch.setattr(ep_ngram_embedding, 'FrozenEPNgramEmbedding', Embedding)
    monkeypatch.setattr(ple_reader, 'PLEShardReader', lambda source: object())
    class Bridge:
        _synchronize_preflight = staticmethod(sync)
        def __init__(self, *_a, **_kw):
            pass
    monkeypatch.setattr(fresh_replay, 'StreamedPLEQwen4Bridge', Bridge)
    monkeypatch.setattr(AutoBridge, 'from_hf_pretrained', lambda *_a, **_kw: SimpleNamespace(hf_pretrained=object()))
    def compare(*_a, **_kw):
        calls.append('actual_compare')
        if bad:
            raise ValueError('HF bytes differ')
        return {'source_keys': 1658, 'mtp_keys': 31, 'ple_keys': 128}
    monkeypatch.setattr(checkpoint_verify, 'verify_restored_weights', compare)
    if bad:
        with pytest.raises(ValueError, match='HF bytes differ'):
            fresh_replay.replay_verified_fresh_init([model], checkpoint='checkpoint', source='source', proof_path=proof_path)
        assert not hasattr(model, '_qwen_sft_fresh_import_replay')
    else:
        assert fresh_replay.replay_verified_fresh_init([model], checkpoint='checkpoint', source='source', proof_path=proof_path) == [model]
        assert model._qwen_sft_fresh_import_replay['source_keys'] == 1658
    assert calls == ['metadata_audit', 'shard_hash', 'load', 'actual_compare']


def test_bad_live_metadata_fails_before_shard_hash_or_model_load(tmp_path, monkeypatch):
    proof = tmp_path / 'proof.json'
    proof.write_text('{}')
    monkeypatch.setattr(train, '_verify_megatron', lambda: tmp_path)
    monkeypatch.setattr(fresh_replay.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(fresh_replay.dist, 'get_world_size', lambda: 16)
    monkeypatch.setattr(fresh_replay.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(fresh_replay.dist, 'all_gather_object', lambda out, value: out.__setitem__(slice(None), [value] * 16))
    monkeypatch.setattr(fresh_replay.dist, 'broadcast_object_list', lambda *_a, **_kw: None)
    monkeypatch.setattr(fresh_replay.StreamedPLEQwen4Bridge, '_synchronize_preflight',
                        staticmethod(lambda error: None if error is None else pytest.fail(str(error))))
    monkeypatch.setattr(fresh_replay, 'validate_proof_local', lambda *_a, **_kw: {'binding': 'checked'})
    monkeypatch.setattr(fresh_replay, '_validate_replay_algorithm_binding', lambda _proof: None)
    def fail_metadata(*_args):
        raise ValueError('truncated shard')
    monkeypatch.setattr(fresh_replay, '_audit_live_metadata', fail_metadata)
    monkeypatch.setattr(fresh_replay, 'validate_proof_shard', lambda *_: pytest.fail('must not hash or load'))
    with pytest.raises(ValueError, match='live metadata audit failed.*truncated shard'):
        fresh_replay.replay_verified_fresh_init([torch.nn.Module()], checkpoint='checkpoint', source='source', proof_path=proof)


def test_world_rank_proof_disagreement_fails_before_metadata_or_load(tmp_path, monkeypatch):
    proof = tmp_path / 'proof.json'
    proof.write_text('{}')
    monkeypatch.setattr(train, '_verify_megatron', lambda: tmp_path)
    monkeypatch.setattr(fresh_replay.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(fresh_replay.dist, 'get_world_size', lambda: 16)
    monkeypatch.setattr(fresh_replay.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(fresh_replay.dist, 'all_gather_object',
                        lambda out, value: out.__setitem__(slice(None), [value] * 15 + ['different']))
    monkeypatch.setattr(fresh_replay.StreamedPLEQwen4Bridge, '_synchronize_preflight',
                        staticmethod(lambda error: None if error is None else pytest.fail(str(error))))
    monkeypatch.setattr(fresh_replay, 'validate_proof_local', lambda *_a, **_kw: {'binding': 'checked'})
    monkeypatch.setattr(fresh_replay, '_validate_replay_algorithm_binding', lambda _proof: None)
    monkeypatch.setattr(fresh_replay, '_audit_live_metadata', lambda *_: pytest.fail('must not audit or load'))
    with pytest.raises(ValueError, match='proof differs across WORLD ranks'):
        fresh_replay.replay_verified_fresh_init([torch.nn.Module()], checkpoint='checkpoint', source='source', proof_path=proof)


def test_live_replay_algorithm_must_match_recorded_snapshot(tmp_path):
    actual = Path(fresh_replay.__file__).resolve().parents[2]
    recorded = tmp_path / 'src/qwen_sft'
    for name in ('assets.py', 'megatron/flash_next/checkpoint_verify.py',
                 'megatron/flash_next/streamed_bridge.py', 'megatron/flash_next/ple_reader.py',
                 'megatron/flash_next/bridge.py'):
        target = recorded / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual / name, target)
    proof = {'independent_report': str(tmp_path / 'report.json')}
    environment = {'packages': {}, 'fla_tilelang': os.environ.get('FLA_TILELANG')}
    (tmp_path / 'report.json').write_text(json.dumps({'resource_preflight': [{'code_snapshot': environment}]}))
    fresh_replay._validate_replay_algorithm_binding(proof)
    environment['packages'] = {'a-test-package': '1.0'}
    (tmp_path / 'report.json').write_text(json.dumps({'resource_preflight': [{'code_snapshot': environment}]}))
    with pytest.raises(ValueError, match='package differs'):
        fresh_replay._validate_replay_algorithm_binding(proof)
    environment['packages'] = {}
    environment['fla_tilelang'] = 'invalid-test-value'
    (tmp_path / 'report.json').write_text(json.dumps({'resource_preflight': [{'code_snapshot': environment}]}))
    with pytest.raises(ValueError, match='FLA_TILELANG differs'):
        fresh_replay._validate_replay_algorithm_binding(proof)
    environment['fla_tilelang'] = os.environ.get('FLA_TILELANG')
    (tmp_path / 'report.json').write_text(json.dumps({'resource_preflight': [{'code_snapshot': environment}]}))
    (recorded / 'megatron/flash_next/checkpoint_verify.py').write_text('changed')
    with pytest.raises(ValueError, match='algorithm differs'):
        fresh_replay._validate_replay_algorithm_binding(proof)
