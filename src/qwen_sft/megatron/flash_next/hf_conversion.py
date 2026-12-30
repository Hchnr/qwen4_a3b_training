"""Build an unwrapped Flash-Next model from the pinned local HF snapshot.

This is an explicit conversion component, not a training entry point. It does
not write or publish a checkpoint; native torch_dist round-trip validation is a
separate required gate and the production recipe remains blocked.
"""

from pathlib import Path
import shutil

from qwen_sft.assets import inspect_weights, verify_model_assets

from .builder import build_flash_next_vl_model
from .grouped_import import BoundedExpertStreamedPLEQwen4Bridge
from .host_init import world_engram_cpu_initialization
from .import_hf import import_hf_weights_checked
from .ple_reader import PLEShardReader
from .setup import prepare_flash_next_training_config
from .streamed_bridge import StreamedPLEQwen4Bridge
from .topology import validate_flash_next_import_topology


def _synchronized_stage(function):
    """Synchronize ordinary Python exceptions before the next WORLD stage."""
    error, result = None, None
    try:
        result = function()
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)
    return result


def import_pinned_flash_next_model(settings, pg_collection, *, initial_checkpoint):
    """Construct and strictly import the pinned BF16 WORLD16/EP8 model.

    The caller must initialize WORLD and the supplied Megatron process groups,
    select its CUDA device, and supply the future initial checkpoint path. All
    ranks must participate. This returns an unwrapped model and does not save
    it: never publish or train with it until distributed checkpoint round-trip,
    completeness and memory gates have passed. Upstream model construction and
    Bridge discovery contain collectives and still need job-level timeout/abort
    for process death or an exception raised inside one of those collectives.
    """
    def preflight():
        settings.validate()
        if not settings.model.is_flash_next:
            raise ValueError('pinned Flash-Next settings are required')
        validate_flash_next_import_topology(pg_collection)
        source = Path(settings.model.hf_path).resolve(strict=True)
        if not isinstance(initial_checkpoint, (str, Path)):
            raise TypeError('initial checkpoint path must be a string or Path')
        checkpoint = Path(initial_checkpoint).resolve(strict=False)
        if checkpoint.exists() or checkpoint == source or checkpoint.is_relative_to(source):
            raise ValueError('initial checkpoint must be a new path outside the HF source')
        if not checkpoint.parent.is_dir():
            raise ValueError('initial checkpoint parent directory must already exist')
        hashes = verify_model_assets(source, settings.model.hf_revision)
        records = inspect_weights(source)
        if len(records) != 1658 or sum(key.startswith('mtp.') for key in records) != 31:
            raise ValueError('pinned HF tensor or MTP inventory differs from Flash-Next')
        source_bytes = sum(record.size for record in records.values())
        minimum_free = (source_bytes * 11 + 9) // 10
        if shutil.disk_usage(checkpoint.parent).free < minimum_free:
            raise ValueError('insufficient available filesystem capacity before model construction')
        return source, checkpoint, hashes, records

    source, checkpoint, hashes, records = _synchronized_stage(preflight)

    def load_config():
        from megatron.bridge import AutoBridge

        auto = AutoBridge.from_hf_pretrained(source, text_only=False, local_files_only=True,
                                             trust_remote_code=True)
        config = prepare_flash_next_training_config(auto.get_model_config(), settings, init=checkpoint)
        return auto, config

    auto, config = _synchronized_stage(load_config)

    def build_model():
        with world_engram_cpu_initialization():
            return build_flash_next_vl_model(config, pg_collection, query_chunk=config.qsa_query_chunk)

    model = _synchronized_stage(build_model)

    def prepare_bridge():
        from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

        embeddings = [m for m in model.modules() if isinstance(m, FrozenEPNgramEmbedding)]
        if len(embeddings) != 1:
            raise ValueError('imported model must have exactly one WORLD Engram')
        reader = PLEShardReader(source)
        embedding, = embeddings
        return BoundedExpertStreamedPLEQwen4Bridge(
            reader, embedding, embedding.weight, expected_group_size=16, mtp_root='mtp',
            max_expert_bytes=64 * 1024 * 1024,
        )

    bridge = _synchronized_stage(prepare_bridge)
    report = import_hf_weights_checked(bridge, auto.hf_pretrained, [model], expected_world_size=16,
                                       expected_source_keys=records, expected_mtp_keys=31)
    report.update(hf_revision=settings.model.hf_revision, hf_source=str(source),
                  initial_checkpoint=str(checkpoint), verified_asset_hashes=hashes,
                  source_tensor_bytes=sum(record.size for record in records.values()),
                  bounded_expert_import=True, bounded_vocab_chunk_bytes=8 * 1024 * 1024,
                  status='IMPORTED_UNPUBLISHED')
    return [model], report
