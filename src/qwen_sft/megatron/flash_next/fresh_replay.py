"""Fail-closed fresh init: bind a prior audit, then replay actual HF comparison."""
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path

import torch.distributed as dist

from .streamed_bridge import StreamedPLEQwen4Bridge
from .verified_import import validate_proof_local, validate_proof_shard


def _validate_replay_algorithm_binding(proof):
    from qwen_sft.assets import sha256_file

    actual = Path(__file__).resolve().parents[2]
    recorded = Path(proof['independent_report']).parent / 'src/qwen_sft'
    for name in ('assets.py', 'megatron/flash_next/checkpoint_verify.py',
                 'megatron/flash_next/streamed_bridge.py', 'megatron/flash_next/ple_reader.py',
                 'megatron/flash_next/bridge.py'):
        if sha256_file(actual / name) != sha256_file(recorded / name):
            raise ValueError(f'live replay algorithm differs from the independent audit: {name}')
    with open(proof['independent_report']) as stream:
        recorded_environment = json.load(stream)['resource_preflight'][0]['code_snapshot']
    for name, expected in recorded_environment['packages'].items():
        try:
            actual_version = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual_version = None
        if actual_version != expected:
            raise ValueError(f'live replay package differs from the independent audit: {name}')
    if os.environ.get('FLA_TILELANG') != recorded_environment['fla_tilelang']:
        raise ValueError('live replay FLA_TILELANG differs from the independent audit')


def _audit_live_metadata(checkpoint, proof):
    from megatron.bridge.conversion.checkpoint import resolve_checkpoint_path
    from .checkpoint_metadata import audit_torch_dist_storage

    actual = audit_torch_dist_storage(resolve_checkpoint_path(checkpoint))
    with open(proof['independent_report']) as stream:
        expected = json.load(stream)['metadata_audit']
    if actual != expected:
        raise ValueError('live checkpoint structure differs from the independent audit')


def replay_verified_fresh_init(models, *, checkpoint, source, proof_path):
    """Verify all shard hashes, load unwrapped weights and repeat all HF comparisons.

    Every WORLD16 rank participates. A proof is only an integrity binding,
    never a substitute for the live replay. Failures inside upstream DCP or
    Bridge collectives still require job-level abort and timeout handling.
    """
    error, proof = None, None
    try:
        if not dist.is_initialized() or dist.get_world_size() != 16 or len(models) != 1:
            raise ValueError('verified fresh initialization requires one model on WORLD16')
        from qwen_sft.train import _verify_megatron

        _verify_megatron()
        proof = validate_proof_local(proof_path, checkpoint=checkpoint, source=source)
        _validate_replay_algorithm_binding(proof)
        with open(proof_path, 'rb') as stream:
            proof_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)
    digests = [None] * 16
    dist.all_gather_object(digests, proof_digest)
    if any(value != digests[0] for value in digests):
        raise ValueError('verified import proof differs across WORLD ranks')

    metadata_error = [None]
    if dist.get_rank() == 0:
        try:
            _audit_live_metadata(checkpoint, proof)
        except Exception as exc:
            metadata_error[0] = f'{type(exc).__name__}: {exc}'
    dist.broadcast_object_list(metadata_error, src=0)
    if metadata_error[0] is not None:
        raise ValueError(f'verified import live metadata audit failed: {metadata_error[0]}')

    error = None
    try:
        validate_proof_shard(proof, dist.get_rank())
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)

    from qwen_sft.megatron.fsdp import load_unwrapped_init_checkpoint

    error = None
    try:
        load_unwrapped_init_checkpoint(models, checkpoint)
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)

    error, setup = None, None
    try:
        from megatron.bridge import AutoBridge
        from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
        from .ple_reader import PLEShardReader

        embedding, = (module for module in models[0].modules() if isinstance(module, FrozenEPNgramEmbedding))
        reader = PLEShardReader(source)
        bridge = StreamedPLEQwen4Bridge(reader, embedding, embedding.weight, expected_group_size=16, mtp_root='mtp')
        auto = AutoBridge.from_hf_pretrained(source, text_only=False, local_files_only=True, trust_remote_code=True)
        setup = bridge, auto.hf_pretrained
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)
    from .checkpoint_verify import verify_restored_weights

    bridge, hf_pretrained = setup
    audit = verify_restored_weights(bridge, hf_pretrained, models, expected_world_size=16,
                                    max_export_tensor_bytes=512 * 1024 * 1024)
    if (audit['source_keys'], audit['mtp_keys'], audit['ple_keys']) != (1658, 31, 128):
        raise ValueError('verified fresh replay did not cover the pinned source inventory')
    models[0]._qwen_sft_fresh_import_replay = {'proof_sha256': proof_digest,
                                               'checkpoint': str(checkpoint), 'source': str(source),
                                               'independent_report_sha256': proof['report_sha256'],
                                               'source_keys': 1658, 'mtp_keys': 31, 'ple_keys': 128}
    return models
