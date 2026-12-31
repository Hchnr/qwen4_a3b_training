"""Guarded Flash-Next configuration and pre-wrap registration.

These helpers only prepare a model config. The production recipe still blocks
Flash-Next until import, checkpoint and training validations are complete.
"""

from functools import partial
from pathlib import Path

import torch

from .model_config import flash_next_config_from_hf, register_flash_next_config_targets
from .pre_wrap import prepare_flash_next_fsdp_model
from .recompute import enable_flash_next_recompute
from .trainability import enable_flash_next_full_sft


FLASH_NEXT_WORLD_SIZE = 16
FLASH_NEXT_ENGRAM_GEOMETRY = (320_001_536, 160)


def prepare_flash_next_training_config(base, settings, *, init=None, resume_checkpoint=None,
                                       dedicated_frozen_lookup_group=False, import_proof=None):
    """Make a strict WORLD16 training config without enabling the recipe.

    ``base`` must be the unmodified pinned HF-derived Bridge config. Fresh
    training requires an imported torch_dist ``init``; resume instead needs a
    separately validated native checkpoint. The caller must construct the
    model inside ``world_engram_cpu_initialization()`` and must restore native
    training hooks on resume because Megatron YAML deliberately omits hooks.
    """
    from qwen_sft.megatron.recipe import _validate_flash_next_architecture

    settings.validate()
    if type(dedicated_frozen_lookup_group) is not bool:
        raise ValueError('dedicated frozen lookup group must be boolean')
    if dedicated_frozen_lookup_group and not settings.model.freeze_ngram_embeddings:
        raise ValueError('dedicated frozen lookup group requires a frozen Engram table')
    if not settings.model.is_flash_next:
        raise ValueError('Flash-Next setup requires its pinned model settings')
    dp = settings.ordinary_dp_size(FLASH_NEXT_WORLD_SIZE)
    settings.gradient_accumulation(dp)
    if (init is None) == (resume_checkpoint is None):
        raise ValueError('choose exactly one initial torch_dist checkpoint or native resume checkpoint')
    if import_proof is not None and (init is None or not isinstance(import_proof, (str, Path))):
        raise ValueError('import proof requires fresh initialization and a string or Path')
    for value in (init, resume_checkpoint):
        if value is not None and not isinstance(value, (str, Path)):
            raise TypeError('checkpoint path must be a string or Path')
    _validate_flash_next_architecture(base)
    if base.pre_wrap_hooks or base.post_wrap_hooks:
        raise ValueError('Flash-Next setup requires an unmodified HF-derived model config')
    from .qsa_packed_shortcut import packed_shortcut_enabled
    packed_shortcut = packed_shortcut_enabled()
    if packed_shortcut:
        import os
        from .qsa_native import dense_implicit_enabled
        if (settings.sft.sequence_length != 3072 or settings.gradient_accumulation(dp) != 2
                or init is None or not settings.model.freeze_ngram_embeddings
                or not dense_implicit_enabled() or os.environ.get('QWEN_THREE_K_VARIANT') != 'B'
                or os.environ.get('QWEN_THREE_K_COMPARISON') != 'single_arm'):
            raise ValueError('packed QSA shortcut requires 3K GA2 fresh frozen-table implicit-dense research')
    model = flash_next_config_from_hf(base, query_chunk=settings.train.qsa_query_chunk,
                                      packed_shortcut=packed_shortcut)
    t = model.transformer
    model.seq_length = settings.sft.sequence_length
    model.init_model_with_meta_device = False
    for name, value in (
        ('bf16', True), ('params_dtype', torch.bfloat16), ('pipeline_dtype', torch.bfloat16),
        ('tensor_model_parallel_size', 1), ('pipeline_model_parallel_size', 1),
        ('context_parallel_size', 1), ('expert_tensor_parallel_size', 1), ('expert_model_parallel_size', 8),
        ('sequence_parallel', False), ('perform_initialization', False), ('use_cpu_initialization', False),
        ('ple_embedding_sharding', 'ep'), ('ple_freeze_ngram_embeddings', True),
        ('moe_router_load_balancing_type', 'none'), ('moe_aux_loss_coeff', 0.0),
        ('moe_expert_capacity_factor', None), ('calculate_per_token_loss', True),
    ):
        setattr(t, name, value)
    trainability = dict(fused_wgrad=settings.train.fused_wgrad, expected_indexers=13)
    if settings.model.freeze_ngram_embeddings:
        trainability['freeze_engram'] = True
    if settings.train.stable_engram_reduction:
        trainability['stable_engram_reduction'] = True
    model.pre_wrap_hooks.append(partial(enable_flash_next_full_sft, **trainability))
    if settings.train.activation_recompute:
        model.pre_wrap_hooks.append(enable_flash_next_recompute)
    preparation = dict(init=init, expected_world_size=FLASH_NEXT_WORLD_SIZE,
                       expected_engram_geometry=FLASH_NEXT_ENGRAM_GEOMETRY,
                       expected_stable_engram_reduction=settings.train.stable_engram_reduction,
                       require_verified_import=True)
    if settings.model.freeze_ngram_embeddings:
        preparation['expected_frozen_engram'] = True
    if dedicated_frozen_lookup_group:
        preparation['dedicated_frozen_lookup_group'] = True
    if import_proof is not None:
        preparation['verified_import_proof'] = import_proof
        preparation['verified_import_source'] = settings.model.hf_path
    model.pre_wrap_hooks.append(partial(prepare_flash_next_fsdp_model, **preparation))
    register_flash_next_config_targets()
    return model
