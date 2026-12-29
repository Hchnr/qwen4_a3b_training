"""Guarded WORLD16 model configuration and pre-wrap hook registration."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip('megatron.bridge')
from megatron.bridge import AutoBridge
from transformers import Qwen4ExpConfig

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.flash_next.builder import FlashNextVLModelBuilder
from qwen_sft.megatron.flash_next.model_config import FlashNextVLModelConfig
from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
from qwen_sft.megatron.flash_next.recompute import enable_flash_next_recompute
from qwen_sft.megatron.flash_next.setup import prepare_flash_next_training_config
from qwen_sft.megatron.flash_next.trainability import enable_flash_next_full_sft


ROOT = Path(__file__).resolve().parents[2]
HF_CONFIG = Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json')


@pytest.fixture(scope='module')
def base():
    if not HF_CONFIG.is_file():
        pytest.skip('pinned Flash-Next HF config is not available')
    hf = Qwen4ExpConfig.from_dict(json.loads(HF_CONFIG.read_text()))
    return AutoBridge.from_hf_config(hf).get_model_config()


@pytest.fixture
def settings():
    value = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k.toml')
    return replace(value, train=replace(value.train, qsa_query_chunk=32))


def test_fresh_config_has_strict_topology_and_ordered_hooks(base, settings):
    original = base.as_dict()
    model = prepare_flash_next_training_config(base, settings, init=Path('/example/imported'))
    assert type(model) is FlashNextVLModelConfig and model.get_builder_cls() is FlashNextVLModelBuilder
    assert base.as_dict() == original and not base.pre_wrap_hooks
    assert model.qsa_query_chunk == 32 and model.seq_length == 2048
    t = model.transformer
    assert t.params_dtype == t.pipeline_dtype == torch.bfloat16 and t.bf16
    assert (t.tensor_model_parallel_size, t.pipeline_model_parallel_size, t.context_parallel_size,
            t.expert_tensor_parallel_size, t.expert_model_parallel_size) == (1, 1, 1, 1, 8)
    assert not model.init_model_with_meta_device and not t.perform_initialization and not t.use_cpu_initialization
    assert t.ple_embedding_sharding == 'ep' and t.ple_freeze_ngram_embeddings and t.calculate_per_token_loss
    hooks = model.pre_wrap_hooks
    assert len(hooks) == 3 and hooks[0].func is enable_flash_next_full_sft
    assert hooks[0].keywords == {'fused_wgrad': False, 'expected_indexers': 13}
    assert hooks[1] is enable_flash_next_recompute and hooks[2].func is prepare_flash_next_fsdp_model
    assert hooks[2].keywords == {'init': Path('/example/imported'), 'expected_world_size': 16,
                                 'expected_engram_geometry': (320_001_536, 160),
                                 'expected_stable_engram_reduction': False,
                                 'require_verified_import': True}
    # Native YAML deliberately omits runtime hooks: resume must call setup again.
    saved = model.as_dict()
    assert 'pre_wrap_hooks' not in saved and saved['qsa_query_chunk'] == 32


def test_resume_rebuilds_hooks_and_does_not_load_fresh_weights(base, settings):
    model = prepare_flash_next_training_config(base, settings, resume_checkpoint=Path('/example/resume'))
    assert model.pre_wrap_hooks[-1].keywords['init'] is None
    assert model.pre_wrap_hooks[-1].keywords['expected_world_size'] == 16


def test_selective_recompute_is_explicit_and_rebuilt_on_resume(base, settings):
    selected = replace(settings, train=replace(settings.train, flash_recompute_stride=2,
                                               flash_recompute_vision=False, flash_recompute_mtp=False))
    selected.validate()
    assert selected.fingerprint != settings.fingerprint
    for source in ({'init': Path('/example/imported')}, {'resume_checkpoint': Path('/example/resume')}):
        model = prepare_flash_next_training_config(base, selected, **source)
        hook = model.pre_wrap_hooks[1]
        assert hook.func is enable_flash_next_recompute
        assert hook.keywords == {'stride': 2, 'vision': False, 'mtp': False}


@pytest.mark.parametrize('changes', [dict(flash_recompute_stride=0), dict(flash_recompute_stride=True),
                                     dict(flash_recompute_vision='false'), dict(flash_recompute_mtp=0),
                                     dict(activation_recompute=False, flash_recompute_stride=2)])
def test_selective_recompute_rejects_invalid_settings(settings, changes):
    with pytest.raises(ValueError, match='recomputation'):
        replace(settings, train=replace(settings.train, **changes)).validate()


def test_stable_mode_is_rebuilt_for_fresh_and_resumed_models(base, settings):
    enabled = replace(settings, train=replace(settings.train, stable_engram_reduction=True))
    for source in ({'init': Path('/example/imported')}, {'resume_checkpoint': Path('/example/resume')}):
        model = prepare_flash_next_training_config(base, enabled, **source)
        assert model.pre_wrap_hooks[0].func is enable_flash_next_full_sft
        assert model.pre_wrap_hooks[0].keywords['stable_engram_reduction'] is True
        assert model.pre_wrap_hooks[-1].keywords['expected_stable_engram_reduction'] is True
        # Checkpoint config deliberately omits runtime hooks, so setup rebuilds it.
        assert 'pre_wrap_hooks' not in model.as_dict()


def test_frozen_owner_mode_is_rebuilt_for_fresh_and_resume(base, settings):
    frozen = replace(settings, model=replace(settings.model, freeze_ngram_embeddings=True))
    for source in ({'init': Path('/example/imported')}, {'resume_checkpoint': Path('/example/resume')}):
        model = prepare_flash_next_training_config(base, frozen, **source)
        assert model.pre_wrap_hooks[0].keywords['freeze_engram'] is True
        assert model.pre_wrap_hooks[-1].keywords['expected_frozen_engram'] is True
        assert model.pre_wrap_hooks[-1].keywords['require_verified_import'] is True


def test_fresh_proof_is_passed_to_replay_but_never_silently_used_for_resume(base, settings):
    frozen = replace(settings, model=replace(settings.model, freeze_ngram_embeddings=True))
    proof = Path('/example/proof.json')
    model = prepare_flash_next_training_config(base, frozen, init=Path('/example/imported'), import_proof=proof)
    assert model.pre_wrap_hooks[-1].keywords['verified_import_proof'] == proof
    assert model.pre_wrap_hooks[-1].keywords['verified_import_source'] == frozen.model.hf_path
    with pytest.raises(ValueError, match='proof requires fresh'):
        prepare_flash_next_training_config(base, frozen, resume_checkpoint='/example/resume', import_proof=proof)


def test_dedicated_lookup_is_explicit_frozen_only_and_rebuilt_on_resume(base, settings):
    frozen = replace(settings, model=replace(settings.model, freeze_ngram_embeddings=True))
    for source in ({'init': Path('/example/imported')}, {'resume_checkpoint': Path('/example/resume')}):
        model = prepare_flash_next_training_config(base, frozen, dedicated_frozen_lookup_group=True, **source)
        assert model.pre_wrap_hooks[-1].keywords['dedicated_frozen_lookup_group'] is True
        assert model.pre_wrap_hooks[-1].keywords['expected_frozen_engram'] is True
        assert model.pre_wrap_hooks[-1].keywords['require_verified_import'] is True
        assert 'pre_wrap_hooks' not in model.as_dict()
    with pytest.raises(ValueError, match='requires a frozen'):
        prepare_flash_next_training_config(base, settings, init='/example/imported',
                                           dedicated_frozen_lookup_group=True)
    with pytest.raises(ValueError, match='boolean'):
        prepare_flash_next_training_config(base, frozen, init='/example/imported',
                                           dedicated_frozen_lookup_group='true')


@pytest.mark.parametrize('init,resume', [(None, None), ('a', 'b')])
def test_requires_one_initialization_source(base, settings, init, resume):
    with pytest.raises(ValueError, match='exactly one'):
        prepare_flash_next_training_config(base, settings, init=init, resume_checkpoint=resume)


def test_rejects_modified_base_before_registering_hooks(base, settings):
    base.pre_wrap_hooks.append(lambda model: model)
    try:
        with pytest.raises(ValueError, match='unmodified HF-derived'):
            prepare_flash_next_training_config(base, settings, init='checkpoint')
    finally:
        base.pre_wrap_hooks.clear()
