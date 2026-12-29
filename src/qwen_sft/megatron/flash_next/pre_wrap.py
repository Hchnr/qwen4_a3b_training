"""Checked Flash-Next initialization before native FSDP wrapping.

This helper is not wired into the guarded production recipe. Fresh verified
initialization rehashes checkpoint shards and replays the HF byte comparison;
native optimizer and full training resume still require separate validation.
"""

import torch.distributed as dist

from qwen_sft.megatron.ep_ngram import trainable_lookup

from .streamed_bridge import StreamedPLEQwen4Bridge


def _validate_model(models, expected_world_size, expected_engram_geometry, init, require_verified_import,
                    expected_stable_engram_reduction, expected_frozen_engram,
                    verified_import_proof, verified_import_source):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    if len(models) != 1 or not dist.is_initialized():
        raise ValueError('Flash-Next requires one model and an initialized WORLD process group')
    if type(require_verified_import) is not bool:
        raise ValueError('require_verified_import must be a boolean')
    if require_verified_import and init is not None and (verified_import_proof is None or verified_import_source is None):
        raise RuntimeError('Flash-Next fresh initialization requires proof and source for actual replay')
    if (verified_import_proof is not None or verified_import_source is not None) and not (require_verified_import and init is not None):
        raise ValueError('verified import proof and source apply only to verified fresh initialization')
    if expected_world_size is not None:
        if type(expected_world_size) is not int or expected_world_size < 1:
            raise ValueError('expected WORLD size must be a positive integer')
        if dist.get_world_size() != expected_world_size:
            raise ValueError(f'Flash-Next requires WORLD size {expected_world_size}')
    StreamedPLEQwen4Bridge._require_materialized_model(models)
    model, = models
    embeddings = [module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding)]
    if len(embeddings) != 1:
        raise ValueError('Flash-Next requires exactly one WORLD Engram')
    embedding, = embeddings
    if expected_stable_engram_reduction is not None:
        if type(expected_stable_engram_reduction) is not bool:
            raise ValueError('expected stable Engram reduction must be a boolean')
        actual = getattr(embedding, '_qwen_sft_stable_dedup_backward', False)
        if type(actual) is not bool or actual != expected_stable_engram_reduction:
            raise ValueError('Engram stable reduction differs from the configured mode')
        if actual and not getattr(embedding, '_qwen_sft_deduplicate_requests', False):
            raise ValueError('stable Engram reduction requires deduplicated requests')
    if expected_engram_geometry is not None:
        if (not isinstance(expected_engram_geometry, tuple) or len(expected_engram_geometry) != 2
                or any(type(value) is not int or value < 1 for value in expected_engram_geometry)):
            raise ValueError('expected Engram geometry must be a positive (rows, width) tuple')
        if (embedding.global_num_embeddings, embedding.embedding_dim) != expected_engram_geometry:
            raise ValueError('Flash-Next Engram geometry differs from the pinned model')
    if (embedding.ep_group is not dist.group.WORLD or embedding.sharding_group is not dist.group.WORLD
            or embedding.ep_size != dist.get_world_size() or embedding.ep_rank != dist.get_rank()
            or dist.get_process_group_ranks(embedding.expt_dp_group) != [dist.get_rank()]):
        raise ValueError('Flash-Next Engram requires WORLD rows and a singleton owner group')
    if type(expected_frozen_engram) is not bool:
        raise ValueError('expected frozen Engram mode must be boolean')
    if (embedding.weight.requires_grad == expected_frozen_engram
            or getattr(embedding, '_qwen_sft_frozen_engram', False) != expected_frozen_engram
            or not getattr(embedding, '_qwen_sft_flash_next_enabled', False)
            or getattr(embedding.forward, '__func__', None) is not trainable_lookup):
        raise ValueError('Flash-Next Engram trainability must be enabled before FSDP preparation and match the mode')


def prepare_flash_next_fsdp_model(models, *, init, expected_world_size=None, expected_engram_geometry=None,
                                  require_verified_import=False, expected_stable_engram_reduction=None,
                                  expected_frozen_engram=False, dedicated_frozen_lookup_group=False,
                                  verified_import_proof=None, verified_import_source=None,
                                  expert_placement=None):
    """Validate all WORLD ranks before loading unwrapped weights and offloading the table.

    Every WORLD rank must enter this hook. A preflight failure leaves the model
    unchanged on all ranks; later checkpoint or process failures need their own
    coordinated abort. The caller must separately establish whether ``init``
    or a subsequent full resume is required for its run. With
    ``require_verified_import=True``, a fresh initialization additionally
    binds its proof, rehashes every checkpoint shard and replays all source
    tensor comparisons before creating host ownership or FSDP wrapping.
    """
    error = None
    try:
        _validate_model(models, expected_world_size, expected_engram_geometry, init, require_verified_import,
                        expected_stable_engram_reduction, expected_frozen_engram,
                        verified_import_proof, verified_import_source)
        if type(dedicated_frozen_lookup_group) is not bool:
            raise ValueError('dedicated frozen lookup group must be boolean')
        if dedicated_frozen_lookup_group and not expected_frozen_engram:
            raise ValueError('dedicated frozen lookup group requires a frozen Engram table')
        if expert_placement is not None and not (require_verified_import and init is not None
                                                  and expected_frozen_engram):
            raise ValueError('expert placement requires verified fresh initialization and frozen Engram')
        if expert_placement is not None:
            from .memory_diagnostic import require_active_expert_placement

            require_active_expert_placement(expert_placement)
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)
    modes = [None] * dist.get_world_size()
    dist.all_gather_object(modes, (expected_frozen_engram, dedicated_frozen_lookup_group))
    if any(mode != modes[0] for mode in modes):
        raise ValueError('Flash-Next frozen Engram or lookup group mode differs across WORLD ranks')
    if require_verified_import and init is not None:
        from .fresh_replay import replay_verified_fresh_init

        replay_verified_fresh_init(models, checkpoint=init, source=verified_import_source,
                                   proof_path=verified_import_proof)
        init = None  # The verified replay already performed the strict load.
    if expert_placement is not None:
        from .expert_diagnostic import install_diagnostic_placement

        install_diagnostic_placement(models, *expert_placement)
    if dedicated_frozen_lookup_group:
        from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
        from .frozen_lookup_group import install_frozen_engram_lookup_group

        embedding, = (module for module in models[0].modules() if isinstance(module, FrozenEPNgramEmbedding))
        install_frozen_engram_lookup_group(embedding, enabled=True)
    from qwen_sft.megatron.fsdp import prepare_fsdp_model

    if expected_frozen_engram:
        return prepare_fsdp_model(models, init=init, has_engram=True, trainable_engram=False,
                                  host_engram=False, frozen_host_engram=True)
    return prepare_fsdp_model(models, init=init, has_engram=True, trainable_engram=True, host_engram=True)
