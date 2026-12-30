"""Integrity bindings for a replay-verified Flash-Next initialization.

This is not a signature or remote attestation: a writable JSON file cannot
prove that a verifier ran. The fresh-load gate must additionally replay the
actual byte comparison before admitting the model.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from qwen_sft.assets import QWEN38_FLASH_NEXT_HF_REVISION, inspect_weights, sha256_file, verify_model_assets


def _read(path):
    return json.loads(Path(path).read_text())


def _source_inventory(root):
    records = inspect_weights(root)
    if (len(records) != 1658 or sum(k.startswith('mtp.') for k in records) != 31
            or sum(r.dtype == 'BF16' for r in records.values()) != 1655
            or sum(r.dtype == 'I64' for r in records.values()) != 3):
        raise ValueError('verified import source inventory differs from pinned Flash-Next')
    manifest = [(name, rec.shard, rec.dtype, rec.shape, rec.size) for name, rec in sorted(records.items())]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def _code_sha256(package):
    sources = [(str(path.relative_to(package)), sha256_file(path)) for path in sorted(package.rglob('*.py'))]
    return hashlib.sha256(json.dumps(sources).encode()).hexdigest()


def _check_report(report, *, checkpoint, source, package, verifier):
    if (report.get('status') != 'CONTENT_AUDIT_PASSED' or report.get('training_use') != 'FORBIDDEN'
            or Path(report.get('checkpoint', '')).resolve() != checkpoint
            or Path(report.get('source', '')).resolve() != source):
        raise ValueError('independent audit identifies an unexpected source or checkpoint')
    weights = report.get('weight_audit', {})
    if ((weights.get('source_keys'), weights.get('mtp_keys'), weights.get('ple_keys')) != (1658, 31, 128)
            or weights.get('training_use') != 'FORBIDDEN'):
        raise ValueError('independent audit lacks the complete pinned HF inventory')
    ranks = weights.get('rank_reports', [])
    if len(ranks) != 16 or {entry.get('rank') for entry in ranks} != set(range(16)):
        raise ValueError('independent audit lacks exactly sixteen rank reports')
    for entry in ranks:
        rank = entry['rank']
        if (entry.get('errors') != [] or entry.get('seen') != 1530
                or entry.get('ple_range') != [rank * 20_000_096, (rank + 1) * 20_000_096]):
            raise ValueError('independent audit has an error, missing key or invalid WORLD row range')
    resources = report.get('resource_preflight', [])
    if len(resources) != 16 or {entry.get('rank') for entry in resources} != set(range(16)):
        raise ValueError('independent audit lacks the sixteen-rank resource record')
    source_hash, verifier_hash = _code_sha256(package), sha256_file(verifier)
    asset_hashes = verify_model_assets(source, QWEN38_FLASH_NEXT_HF_REVISION)
    for entry in resources:
        code = entry.get('code_snapshot', {})
        if (Path(entry.get('source', '')).resolve() != source
                or Path(entry.get('checkpoint', '')).resolve() != checkpoint
                or entry.get('asset_hashes') != asset_hashes or entry.get('verifier_sha256') != verifier_hash
                or code.get('code_sha256') != source_hash
                or code.get('megatron_revision') != '5c5da125f91bad5503894347972bfd876f38e60d'):
            raise ValueError('independent audit is not bound to the pinned verifier code and assets')
    return asset_hashes


def build_import_proof(run_directory, output):
    """Bind a completed CPU audit and the actual independent report, without editing either."""
    run = Path(run_directory).resolve(strict=True)
    checkpoint = (run / 'checkpoint').resolve(strict=True)
    report_path, audit_path = run / 'independent-content-audit.json', run / 'cpu-audit-report.json'
    report, cpu = _read(report_path), _read(audit_path)
    source = Path(report['source']).resolve(strict=True)
    output = Path(output)
    if output.is_symlink():
        raise ValueError('proof output cannot be a symbolic link')
    output = output.resolve(strict=False)
    if (output.exists() or not output.parent.is_dir() or output.is_relative_to(checkpoint)
            or output.is_relative_to(source)):
        raise ValueError('proof output must be new and outside checkpoint and source')
    assets = _check_report(report, checkpoint=checkpoint, source=source,
                           package=run / 'src/qwen_sft', verifier=run / 'flash_next_verify.py')
    state_path, metadata_path = checkpoint / 'flash_next_conversion_state.json', checkpoint / 'iter_0000000/.metadata'
    state = _read(state_path)
    if state.get('status') != 'UNVERIFIED' or state.get('training_use') != 'FORBIDDEN':
        raise ValueError('staging state must remain UNVERIFIED/FORBIDDEN')
    if cpu.get('status') != 'STRUCTURE_AND_SHARD_HASH_PASS_CONTENT_UNVERIFIED' or cpu.get('training_use') != 'FORBIDDEN':
        raise ValueError('completed CPU structure and shard hash audit is required')
    metadata = cpu['metadata']
    if (metadata['checkpoint_state_sha256'] != sha256_file(state_path)
            or metadata['metadata_sha256'] != sha256_file(metadata_path)
            or metadata['run_config_sha256'] != sha256_file(checkpoint / 'iter_0000000/run_config.yaml')
            or metadata['tracker_sha256'] != sha256_file(checkpoint / 'latest_checkpointed_iteration.txt')
            or metadata['source_manifest_sha256'] != sha256_file(run / 'source.sha256')
            or report.get('metadata_audit') != {key: metadata[key] for key in
                 ('tensor_entries', 'tensor_chunks', 'storage_entries', 'storage_files')}):
        raise ValueError('metadata or staging state differs from independently audited artifacts')
    expected = {f'__{rank}_0.distcp' for rank in range(16)}
    shard_hashes = cpu.get('sha256', {})
    if set(shard_hashes) != expected or set(metadata['physical_shard_bytes']) != expected:
        raise ValueError('all sixteen audited checkpoint shard hashes are required')
    shards = {}
    for name in sorted(expected):
        digest, size = shard_hashes[name], metadata['physical_shard_bytes'][name]
        path = checkpoint / 'iter_0000000' / name
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or not path.is_file() or path.stat().st_size != size):
            raise ValueError(f'invalid audited checkpoint shard: {name}')
        shards[name] = {'bytes': size, 'sha256': digest}
    proof = {'version': 1, 'kind': 'INTEGRITY_BINDING_REQUIRES_FRESH_REPLAY',
             'checkpoint': str(checkpoint), 'source': str(source), 'revision': QWEN38_FLASH_NEXT_HF_REVISION,
             'independent_report': str(report_path), 'report_sha256': sha256_file(report_path),
             'cpu_audit': str(audit_path), 'cpu_audit_sha256': sha256_file(audit_path),
             'state_sha256': sha256_file(state_path), 'metadata_sha256': sha256_file(metadata_path),
             'run_config_sha256': sha256_file(checkpoint / 'iter_0000000/run_config.yaml'),
             'tracker_sha256': sha256_file(checkpoint / 'latest_checkpointed_iteration.txt'),
             'source_manifest': str(run / 'source.sha256'), 'source_manifest_sha256': sha256_file(run / 'source.sha256'),
             'verifier_script': str(run / 'flash_next_verify.py'),
             'verifier_sha256': sha256_file(run / 'flash_next_verify.py'),
             'source_code_sha256': _code_sha256(run / 'src/qwen_sft'), 'asset_hashes': assets,
             'source_inventory_sha256': _source_inventory(source), 'shards': shards,
             'training_use': 'FORBIDDEN_UNTIL_FRESH_REPLAY_AND_RECIPE_GATES'}
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, prefix='.flash-next-proof-', delete=False) as stream:
            temp_name = stream.name
            json.dump(proof, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp_name, output)
        directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temp_name:
            Path(temp_name).unlink(missing_ok=True)
    return proof


def validate_proof_local(proof_path, *, checkpoint, source):
    """Check immutable bindings; this alone must never admit a training model."""
    proof = _read(proof_path)
    checkpoint, source = Path(checkpoint).resolve(strict=True), Path(source).resolve(strict=True)
    resolved_proof = Path(proof_path).resolve(strict=True)
    state = _read(checkpoint / 'flash_next_conversion_state.json')
    if (proof.get('version') != 1 or proof.get('kind') != 'INTEGRITY_BINDING_REQUIRES_FRESH_REPLAY'
            or proof.get('training_use') != 'FORBIDDEN_UNTIL_FRESH_REPLAY_AND_RECIPE_GATES'
            or proof.get('checkpoint') != str(checkpoint) or proof.get('source') != str(source)
            or proof.get('revision') != QWEN38_FLASH_NEXT_HF_REVISION
            or resolved_proof.is_relative_to(checkpoint) or resolved_proof.is_relative_to(source)
            or state.get('status') != 'UNVERIFIED' or state.get('training_use') != 'FORBIDDEN'):
        raise ValueError('verified import proof is for another checkpoint, source or revision')
    for filename, expected in ((checkpoint / 'flash_next_conversion_state.json', proof['state_sha256']),
                               (checkpoint / 'iter_0000000/.metadata', proof['metadata_sha256']),
                               (checkpoint / 'iter_0000000/run_config.yaml', proof['run_config_sha256']),
                               (checkpoint / 'latest_checkpointed_iteration.txt', proof['tracker_sha256']),
                               (Path(proof['independent_report']), proof['report_sha256']),
                               (Path(proof['cpu_audit']), proof['cpu_audit_sha256']),
                               (Path(proof['source_manifest']), proof['source_manifest_sha256']),
                               (Path(proof['verifier_script']), proof['verifier_sha256'])):
        if sha256_file(filename) != expected:
            raise ValueError(f'verified import binding changed: {filename}')
    run = Path(proof['independent_report']).parent
    assets = _check_report(_read(proof['independent_report']), checkpoint=checkpoint, source=source,
                           package=run / 'src/qwen_sft', verifier=Path(proof['verifier_script']))
    if (assets != proof['asset_hashes'] or _source_inventory(source) != proof['source_inventory_sha256']
            or _code_sha256(run / 'src/qwen_sft') != proof['source_code_sha256']):
        raise ValueError('verified import source, inventory or verifier snapshot changed')
    expected = {f'__{rank}_0.distcp' for rank in range(16)}
    if set(proof.get('shards', {})) != expected:
        raise ValueError('verified import proof lacks the sixteen shards')
    return proof


def validate_proof_shard(proof, rank):
    """Each rank hashes exactly one distinct checkpoint file."""
    if type(rank) is not int or not 0 <= rank < 16:
        raise ValueError('verified import shard rank must be in WORLD16')
    name = f'__{rank}_0.distcp'
    expected = proof['shards'][name]
    path = Path(proof['checkpoint']) / 'iter_0000000' / name
    if not path.is_file() or path.stat().st_size != expected['bytes'] or sha256_file(path) != expected['sha256']:
        raise ValueError(f'verified import checkpoint shard changed: {name}')
