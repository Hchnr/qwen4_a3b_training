import hashlib
import json
from pathlib import Path

import pytest

from qwen_sft.megatron.flash_next import verified_import as vi


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path, monkeypatch):
    run, source = tmp_path / 'run', tmp_path / 'source'
    checkpoint, package = run / 'checkpoint', run / 'src/qwen_sft'
    iteration = checkpoint / 'iter_0000000'
    iteration.mkdir(parents=True)
    package.mkdir(parents=True)
    source.mkdir()
    (package / 'example.py').write_text('x = 1\n')
    (run / 'flash_next_verify.py').write_text('verifier\n')
    (run / 'source.sha256').write_text('manifest\n')
    (checkpoint / 'flash_next_conversion_state.json').write_text(json.dumps({'status': 'UNVERIFIED', 'training_use': 'FORBIDDEN'}))
    (checkpoint / 'latest_checkpointed_iteration.txt').write_text('0\n')
    (iteration / '.metadata').write_bytes(b'metadata')
    (iteration / 'run_config.yaml').write_text('config')
    shards, sizes = {}, {}
    for rank in range(16):
        path = iteration / f'__{rank}_0.distcp'
        path.write_bytes(bytes([rank]) * 16)
        shards[path.name], sizes[path.name] = _sha(path), path.stat().st_size
    metadata = {'tensor_entries': 2, 'tensor_chunks': 16, 'storage_entries': 16,
                'storage_files': sorted(shards), 'physical_shard_bytes': sizes,
                'checkpoint_state_sha256': _sha(checkpoint / 'flash_next_conversion_state.json'),
                'metadata_sha256': _sha(iteration / '.metadata'), 'run_config_sha256': _sha(iteration / 'run_config.yaml'),
                'tracker_sha256': _sha(checkpoint / 'latest_checkpointed_iteration.txt'),
                'source_manifest_sha256': _sha(run / 'source.sha256')}
    (run / 'cpu-audit-report.json').write_text(json.dumps({
        'status': 'STRUCTURE_AND_SHARD_HASH_PASS_CONTENT_UNVERIFIED', 'training_use': 'FORBIDDEN',
        'metadata': metadata, 'sha256': shards,
    }))
    assets = {'config': 'pinned'}
    monkeypatch.setattr(vi, 'verify_model_assets', lambda path, rev: assets)
    monkeypatch.setattr(vi, '_source_inventory', lambda path: 'pinned-inventory')
    code = vi._code_sha256(package)
    report = {'status': 'CONTENT_AUDIT_PASSED', 'training_use': 'FORBIDDEN',
              'source': str(source), 'checkpoint': str(checkpoint),
              'metadata_audit': {key: metadata[key] for key in ('tensor_entries', 'tensor_chunks', 'storage_entries', 'storage_files')},
              'weight_audit': {'source_keys': 1658, 'mtp_keys': 31, 'ple_keys': 128, 'training_use': 'FORBIDDEN',
                               'rank_reports': [{'rank': rank, 'seen': 1530, 'errors': [],
                                                 'ple_range': [rank*20_000_096, (rank+1)*20_000_096]}
                                                for rank in range(16)]},
              'resource_preflight': [{'rank': rank, 'source': str(source), 'checkpoint': str(checkpoint),
                                      'asset_hashes': assets,
                                      'verifier_sha256': _sha(run / 'flash_next_verify.py'),
                                      'code_snapshot': {'code_sha256': code,
                                                        'megatron_revision': '5c5da125f91bad5503894347972bfd876f38e60d'}}
                                     for rank in range(16)]}
    (run / 'independent-content-audit.json').write_text(json.dumps(report))
    return run, source, checkpoint, report


def test_proof_binds_all_files_and_never_overwrites(tmp_path, monkeypatch):
    run, source, checkpoint, _ = _fixture(tmp_path, monkeypatch)
    path = tmp_path / 'proof.json'
    proof = vi.build_import_proof(run, path)
    assert proof['kind'] == 'INTEGRITY_BINDING_REQUIRES_FRESH_REPLAY'
    assert vi.validate_proof_local(path, checkpoint=checkpoint, source=source) == proof
    for rank in range(16):
        vi.validate_proof_shard(proof, rank)
    with pytest.raises(ValueError, match='must be new'):
        vi.build_import_proof(run, path)
    (checkpoint / 'iter_0000000/__7_0.distcp').write_bytes(b'x' * 16)
    with pytest.raises(ValueError, match='shard changed'):
        vi.validate_proof_shard(proof, 7)


def test_proof_rejects_report_tampering_revision_and_missing_key(tmp_path, monkeypatch):
    run, source, checkpoint, report = _fixture(tmp_path, monkeypatch)
    output = tmp_path / 'proof.json'
    report['weight_audit']['rank_reports'][3]['seen'] = 1529
    (run / 'independent-content-audit.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='missing key'):
        vi.build_import_proof(run, output)
    assert not output.exists()
    report['weight_audit']['rank_reports'][3]['seen'] = 1530
    (run / 'independent-content-audit.json').write_text(json.dumps(report))
    proof = vi.build_import_proof(run, output)
    proof['revision'] = 'wrong'
    output.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match='revision'):
        vi.validate_proof_local(output, checkpoint=checkpoint, source=source)
    proof['revision'] = vi.QWEN38_FLASH_NEXT_HF_REVISION
    output.write_text(json.dumps(proof))
    (run / 'independent-content-audit.json').write_text('{}')
    with pytest.raises(ValueError, match='binding changed'):
        vi.validate_proof_local(output, checkpoint=checkpoint, source=source)
