"""Checked Flash-Next initialization before native FSDP wrapping.

This helper is not wired into the guarded production recipe. It prevents
silent ``load_state_dict`` writes to meta tensors and checks Engram ownership;
it does not allocate tensors or verify checkpoint content and optimizer state.
"""

import torch.distributed as dist

from qwen_sft.megatron.ep_ngram import trainable_lookup

from .streamed_bridge import StreamedPLEQwen4Bridge


def _validate_model(models, expected_world_size, expected_engram_geometry, init, require_verified_import,
                    expected_stable_engram_reduction):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    if len(models) != 1 or not dist.is_initialized():
        raise ValueError('Flash-Next requires one model and an initialized WORLD process group')
    if type(require_verified_import) is not bool:
        raise ValueError('require_verified_import must be a boolean')
    if require_verified_import and init is not None:
        # No production 1658-key HF -> torch_dist -> HF verifier exists yet.
        # A tracker or self-declared status file alone must never open this gate.
        raise RuntimeError('Flash-Next initial checkpoint verification gate is not implemented')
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
    if (not embedding.weight.requires_grad or not getattr(embedding, '_qwen_sft_flash_next_enabled', False)
            or getattr(embedding.forward, '__func__', None) is not trainable_lookup):
        raise ValueError('Flash-Next Engram trainability must be enabled before FSDP preparation')


def prepare_flash_next_fsdp_model(models, *, init, expected_world_size=None, expected_engram_geometry=None,
                                  require_verified_import=False, expected_stable_engram_reduction=None):
    """Validate all WORLD ranks before loading unwrapped weights and offloading the table.

    Every WORLD rank must enter this hook. A preflight failure leaves the model
    unchanged on all ranks; later checkpoint or process failures need their own
    coordinated abort. The caller must separately establish whether ``init``
    or a subsequent full resume is required for its run. With
    ``require_verified_import=True``, fresh initialization is intentionally
    blocked until the production HF round-trip verifier is implemented.
    """
    error = None
    try:
        _validate_model(models, expected_world_size, expected_engram_geometry, init, require_verified_import,
                        expected_stable_engram_reduction)
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)
    from qwen_sft.megatron.fsdp import prepare_fsdp_model

    return prepare_fsdp_model(models, init=init, has_engram=True, trainable_engram=True, host_engram=True)
