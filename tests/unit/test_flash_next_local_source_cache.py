import hashlib
import json
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tools import flash_next_local_source_cache as c


@pytest.fixture
def tmp_path():
    # The shared workspace filesystem may not support RENAME_NOREPLACE;
    # this prototype targets a node-local filesystem and fails closed there.
    with tempfile.TemporaryDirectory(prefix='flash-source-cache-test-', dir='/tmp') as directory:
        yield Path(directory)


def setup(tmp_path):
    source = tmp_path/'hf'; source.mkdir()
    data = {'layer.weight': torch.arange(64, dtype=torch.bfloat16).reshape(8,8)}
    save_file(data, str(source/'model.safetensors'))
    (source/'config.json').write_text('{"architecture":"fixture"}')
    proof = tmp_path/'proof.json'
    proof.write_text(json.dumps({'kind':'INTEGRITY_BINDING_REQUIRES_FRESH_REPLAY','source':str(source)}))
    proof_sha = hashlib.sha256(proof.read_bytes()).hexdigest()
    m = c.manifest_source(source, proof, proof_sha)
    mp = tmp_path/'manifest.json'; mp.write_text(json.dumps(m))
    mh = hashlib.sha256(mp.read_bytes()).hexdigest()
    return source, proof, m, mp, mh, data


def test_real_safetensors_roundtrip(tmp_path):
    source, proof, m, mp, mh, data = setup(tmp_path)
    loaded = c.load_manifest(mp, mh)
    cache = tmp_path/'local'
    result = c.populate(source, cache, loaded)
    assert result['status'] == 'BYTE_MATCH_AT_VERIFICATION_TIME_ONLY'
    assert result['training_use'].startswith('FORBIDDEN')
    assert m['logical_source'] == str(source)
    with safe_open(cache/'model.safetensors', framework='pt') as f:
        assert torch.equal(f.get_tensor('layer.weight'), data['layer.weight'])
    assert c.verify_tree(cache, loaded)['files'] == 2


def test_proof_and_manifest_need_expected_digest(tmp_path):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    with pytest.raises(ValueError, match='proof digest'): c.manifest_source(source, proof, '0'*64)
    with pytest.raises(ValueError, match='manifest digest'): c.load_manifest(mp, '0'*64)
    proof.write_text(json.dumps({'kind':'INTEGRITY_BINDING_REQUIRES_FRESH_REPLAY','source':'/wrong'}))
    with pytest.raises(ValueError, match='proof identity'): c.manifest_source(source, proof, hashlib.sha256(proof.read_bytes()).hexdigest())


def test_source_modified_after_manifest_refuses_and_leaves_no_published_cache(tmp_path):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    (source/'config.json').write_text('X' * (source/'config.json').stat().st_size)
    cache = tmp_path/'local'
    with pytest.raises(ValueError, match='source changed or bytes mismatch'): c.populate(source, cache, m)
    assert not cache.exists()
    assert not list(tmp_path.glob('.flash-cache-incomplete-*'))


def test_cache_corruption_missing_extra_and_symlink_refused(tmp_path):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    cache = tmp_path/'local'; c.populate(source, cache, m)
    f = cache/'config.json'; f.chmod(0o644); f.write_text('X'*f.stat().st_size)
    with pytest.raises(ValueError, match='bytes mismatch'): c.verify_tree(cache, m)
    f.unlink()
    with pytest.raises(ValueError, match='inventory mismatch'): c.verify_tree(cache, m)
    f.symlink_to(source/'config.json')
    with pytest.raises(ValueError, match='non-regular'): c.verify_tree(cache, m)
    f.unlink(); f.write_bytes((source/'config.json').read_bytes()); (cache/'extra').touch()
    with pytest.raises(ValueError, match='inventory mismatch'): c.verify_tree(cache, m)


def test_symlink_source_and_existing_destination_refused(tmp_path):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    cache = tmp_path/'local'; cache.mkdir()
    with pytest.raises(ValueError, match='destination exists'): c.populate(source, cache, m)
    (source/'link').symlink_to(source/'config.json')
    with pytest.raises(ValueError, match='non-regular'): c.populate(source, tmp_path/'other', m)


def test_manifest_path_traversal_and_duplicate_refused(tmp_path):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    for bad in ('../outside', '/etc/passwd', 'a//b'):
        m['files'][0]['path'] = bad; mp.write_text(json.dumps(m))
        with pytest.raises(ValueError): c.load_manifest(mp, hashlib.sha256(mp.read_bytes()).hexdigest())
    m['files'][0] = dict(m['files'][1]); mp.write_text(json.dumps(m))
    with pytest.raises(ValueError): c.load_manifest(mp, hashlib.sha256(mp.read_bytes()).hexdigest())


def test_atomic_publication_failure_leaves_no_visible_cache(tmp_path, monkeypatch):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    def fail(*_): raise OSError('injected publication failure')
    monkeypatch.setattr(c, 'rename_noreplace', fail)
    with pytest.raises(OSError, match='injected'): c.populate(source, tmp_path/'local', m)
    assert not (tmp_path/'local').exists()
    assert not list(tmp_path.glob('.flash-cache-incomplete-*'))


def test_actual_writable_view_rejected_and_identity_remains_fail_closed(tmp_path):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    cache = tmp_path/'local'; c.populate(source, cache, m)
    with pytest.raises(ValueError, match='not read-only'):
        c.bind_diagnostic_identity(cache=cache, manifest_path=mp, manifest_sha256=mh,
            proof_path=proof, proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(), logical_source=source)


def test_binding_identity_and_content_even_with_fake_immutable_guard(tmp_path, monkeypatch):
    source, proof, m, mp, mh, _ = setup(tmp_path)
    cache = tmp_path/'local'; c.populate(source, cache, m)
    monkeypatch.setattr(c, 'immutable_local_view', lambda _: {'test_fake_guard': True})
    kw = dict(cache=cache, manifest_path=mp, manifest_sha256=mh, proof_path=proof,
              proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(), logical_source=source)
    bound = c.bind_diagnostic_identity(**kw)
    assert bound['logical_source'] == str(source) and bound['physical_source'] == str(cache)
    assert bound['training_use'].startswith('FORBIDDEN')
    kw['proof_sha256'] = '0'*64
    with pytest.raises(ValueError, match='identity mismatch'): c.bind_diagnostic_identity(**kw)
    kw['proof_sha256'] = hashlib.sha256(proof.read_bytes()).hexdigest()
    f=cache/'config.json'; f.chmod(0o644); f.write_text('X' * f.stat().st_size)
    with pytest.raises(ValueError, match='bytes mismatch'): c.bind_diagnostic_identity(**kw)
