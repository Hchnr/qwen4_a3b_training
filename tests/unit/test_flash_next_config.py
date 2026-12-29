from dataclasses import replace
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "configs/run"


@pytest.mark.parametrize("name,steps,length", [
    ("2k", 2, 2048), ("4k", 10, 4096), ("weighted", 100, 4096),
])
def test_flash_next_configuration(name, steps, length):
    settings = load_run_settings(RUNS / f"flash_next_16gpu_{name}.toml")
    assert settings.model.is_flash_next and settings.model.mtp
    assert settings.train.train_iters == steps and settings.sft.sequence_length == length
    assert settings.ordinary_dp_size(16) == 16
    assert settings.gradient_accumulation(16) == 1
    with pytest.raises(ValueError, match="16 ranks"):
        settings.ordinary_dp_size(8)


@pytest.mark.parametrize("change", [
    {"model": {"mtp": False}},
    {"model": {"text_only": True}},
    {"model": {"ple_embedding_sharding": "ep"}},
    {"model": {"hf_revision": "0" * 40}},
    {"train": {"qsa_kl_weight": 0}},
    {"train": {"mtp_loss_weight": float("nan")}},
    {"train": {"host_engram": False}},
    {"train": {"fp8": "hybrid"}},
    {"parallel": {"ep": 16}},
])
def test_flash_next_rejects_incomplete_training(change):
    settings = load_run_settings(RUNS / "flash_next_16gpu_2k.toml")
    for section, values in change.items():
        settings = replace(settings, **{section: replace(getattr(settings, section), **values)})
    with pytest.raises(ValueError):
        settings.validate()


def test_flash_next_fingerprint_and_batch_validation():
    settings = load_run_settings(RUNS / "flash_next_16gpu_2k.toml")
    changed = replace(settings, train=replace(settings.train, qsa_kl_weight=0.001))
    assert settings.fingerprint != changed.fingerprint
    bad_batch = replace(settings, train=replace(settings.train, global_batch_size=17))
    with pytest.raises(ValueError, match="Global batch"):
        bad_batch.gradient_accumulation(16)


def test_stable_engram_mode_is_explicit_and_persisted_for_strict_resume():
    from qwen_sft.train import _run_snapshot

    settings = load_run_settings(RUNS / "flash_next_16gpu_2k.toml")
    assert settings.train.stable_engram_reduction is False
    enabled = replace(settings, train=replace(settings.train, stable_engram_reduction=True))
    enabled.validate()
    assert load_run_settings(RUNS / 'flash_next_16gpu_2k_stable.toml') == enabled
    assert settings.fingerprint != enabled.fingerprint
    saved_disabled = _run_snapshot(settings, 16)
    saved_enabled = _run_snapshot(enabled, 16)
    assert 'stable_engram_reduction' not in saved_disabled['settings']['train']
    assert saved_enabled['settings']['train']['stable_engram_reduction'] is True
    # Strict resume compares the entire saved run snapshot.
    assert saved_disabled != saved_enabled

    invalid = replace(settings, train=replace(settings.train, stable_engram_reduction=1))
    with pytest.raises(ValueError, match='must be a boolean'):
        invalid.validate()
    old = load_run_settings(RUNS / 'debug8.toml')
    old_snapshot = _run_snapshot(old, 8)['settings']
    assert 'stable_engram_reduction' not in old_snapshot['train']
    assert 'flash_context_mode' not in old_snapshot['data']
    assert not {'mtp_loss_weight', 'qsa_kl_weight', 'qsa_query_chunk'} & old_snapshot['train'].keys()
    old_enabled = replace(old, train=replace(old.train, stable_engram_reduction=True))
    with pytest.raises(ValueError, match='requires the pinned Flash-Next model'):
        old_enabled.validate()


def test_frozen_table_mode_is_explicit_and_changes_resume_identity():
    from qwen_sft.train import _run_snapshot

    trainable = load_run_settings(RUNS / 'flash_next_16gpu_2k.toml')
    frozen = load_run_settings(RUNS / 'flash_next_16gpu_2k_frozen_engram.toml')
    assert frozen == replace(trainable, model=replace(trainable.model, freeze_ngram_embeddings=True))
    assert frozen.model.trainable == 'all' and not frozen.model.text_only
    assert frozen.train.host_engram and frozen.train.optimizer_cpu_offload
    assert frozen.fingerprint != trainable.fingerprint
    saved = _run_snapshot(frozen, 16)
    assert saved['settings']['model']['freeze_ngram_embeddings'] is True
    assert saved != _run_snapshot(trainable, 16)

    invalid = replace(frozen, train=replace(frozen.train, stable_engram_reduction=True))
    with pytest.raises(ValueError, match='requires a trainable n-gram table'):
        invalid.validate()
    old = load_run_settings(RUNS / 'debug8.toml')
    old_frozen = replace(old, model=replace(old.model, freeze_ngram_embeddings=True))
    with pytest.raises(ValueError, match='Unsupported model'):
        old_frozen.validate()


def test_fixed_advance_recipe_keeps_frozen_model_and_uses_three_sources():
    settings = load_run_settings(RUNS / 'flash_next_16gpu_2k_fixed_advance_ga4.toml')
    assert settings.data.mode == 'fixed_advance'
    assert settings.data.fixed_sources == (27, 30, 52)
    assert settings.sft.packing and settings.sft.fixed_length_padding
    assert settings.sft.sequence_length == settings.sft.max_sequence_length == settings.sft.pack_token_budget == 2048
    assert settings.model.freeze_ngram_embeddings and settings.model.trainable == 'all'
    assert settings.train.global_batch_size == 64 and settings.gradient_accumulation(16) == 4


def test_fixed_advance_rejects_nonzero_skip_budget():
    settings = load_run_settings(RUNS / 'flash_next_16gpu_2k_fixed_advance_ga4.toml')
    invalid = replace(settings, data=replace(settings.data, max_candidate_skips=1))
    with pytest.raises(ValueError, match='fixed_advance requires a zero candidate skip budget'):
        invalid.validate()
