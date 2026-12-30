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


def test_long_packed_diagnostics_keep_real_examples_and_freeze_scope():
    ga2 = load_run_settings(RUNS / 'flash_next_16gpu_2k_frozen_engram_bucketed_ga2_diagnostic.toml')
    four = load_run_settings(RUNS / 'flash_next_16gpu_4k_packed_frozen_engram_bucketed_diagnostic.toml')
    eight = load_run_settings(RUNS / 'flash_next_16gpu_8k_packed_frozen_engram_bucketed_diagnostic.toml')
    for settings, budget in ((four, 4096), (eight, 8192)):
        assert settings.model.freeze_ngram_embeddings and settings.model.trainable == 'all'
        assert not settings.model.text_only and settings.model.mtp
        assert settings.data.flash_context_mode == 'native'
        assert settings.sft.max_sequence_length == 2048 and settings.sft.sequence_length == budget
        assert settings.sft.packing and settings.sft.fixed_length_padding
        assert settings.train.precision == 'bf16' and settings.train.micro_batch_size == 1
        assert settings.train.global_batch_size == 16 and settings.gradient_accumulation(16) == 1
        assert settings.train.optimizer_cpu_offload and settings.train.cpu_optimizer_bucket_bytes == 3 << 30
        assert settings.train.train_iters == 12
    assert ga2.gradient_accumulation(16) == 2
    assert ga2.sft.sequence_length * ga2.gradient_accumulation(16) == four.sft.sequence_length
    assert len({ga2.fingerprint, four.fingerprint, eight.fingerprint}) == 3


def test_stage4_configs_have_matching_physical_work_and_training_scope():
    baseline = load_run_settings(RUNS / 'flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    b = load_run_settings(RUNS / 'flash_next_16gpu_stage4_2k_ga3_diagnostic.toml.draft')
    c = load_run_settings(RUNS / 'flash_next_16gpu_stage4_3k_ga2_diagnostic.toml.draft')
    for settings, budget, batch, ga in ((b, 2048, 48, 3), (c, 3072, 32, 2)):
        assert settings.model.freeze_ngram_embeddings and settings.model.trainable == 'all'
        assert not settings.model.text_only and settings.model.mtp
        assert settings.data.mode == 'fixed' and settings.data.flash_context_mode == 'native'
        assert settings.sft.max_sequence_length == 2048 and settings.sft.sequence_length == budget
        assert settings.sft.packing and settings.sft.fixed_length_padding
        assert settings.train.precision == 'bf16' and settings.train.micro_batch_size == 1
        assert settings.train.global_batch_size == batch and settings.gradient_accumulation(16) == ga
        assert settings.train.optimizer_cpu_offload and settings.train.cpu_optimizer_bucket_bytes == 3 << 30
        assert settings.train.train_iters == 60 and settings.ordinary_dp_size(16) == 16
    assert b.sft.sequence_length * b.gradient_accumulation(16) == 6144
    assert c.sft.sequence_length * c.gradient_accumulation(16) == 6144
    assert baseline.sft.sequence_length * baseline.gradient_accumulation(16) == 8192
    assert len({baseline.fingerprint, b.fingerprint, c.fingerprint}) == 3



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
