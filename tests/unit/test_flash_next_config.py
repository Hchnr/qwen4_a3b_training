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


def test_packed_qsa_shortcut_is_opt_in_and_part_of_strict_identity():
    from qwen_sft.train import _run_snapshot

    base = load_run_settings(RUNS / 'flash_next_16gpu_native4k_ga1_diagnostic.toml')
    enabled = load_run_settings(RUNS / 'flash_next_16gpu_native4k_ga1_shortcut_diagnostic.toml')
    assert base.train.qsa_packed_shortcut is False
    assert enabled == replace(base, train=replace(base.train, qsa_packed_shortcut=True))
    assert base.fingerprint == '5f82e1f9e7b836287576ef53f2d62dd5c6c82e3d254f0e1fbcae08a041802a7d'
    assert enabled.fingerprint != base.fingerprint
    assert 'qsa_packed_shortcut' not in _run_snapshot(base, 16)['settings']['train']
    assert _run_snapshot(enabled, 16)['settings']['train']['qsa_packed_shortcut'] is True
    with pytest.raises(ValueError, match='boolean'):
        replace(base, train=replace(base.train, qsa_packed_shortcut=1)).validate()
    unrelated = load_run_settings(RUNS / 'debug8.toml')
    with pytest.raises(ValueError, match='requires the pinned Flash-Next model'):
        replace(unrelated, train=replace(unrelated.train, qsa_packed_shortcut=True)).validate()


def test_static_compile_flags_are_persisted_only_when_enabled():
    from qwen_sft.train import _run_snapshot

    base = load_run_settings(RUNS / 'flash_next_16gpu_native4k_ga1_shortcut_diagnostic.toml')
    candidate = load_run_settings(RUNS / 'flash_next_16gpu_native4k_ga1_shortcut_static_diagnostic.toml')
    before = _run_snapshot(base, 16)['settings']['train']
    after = _run_snapshot(candidate, 16)['settings']['train']
    assert 'flash_compile_static' not in before
    assert 'flash_compile_eager_chunked_ce' not in before
    assert after['flash_compile_static'] is True
    assert after['flash_compile_eager_chunked_ce'] is True
    assert candidate.fingerprint != base.fingerprint

    old = load_run_settings(RUNS / 'debug8.toml')
    old_train = _run_snapshot(old, 8)['settings']['train']
    assert 'flash_compile_static' not in old_train
    assert 'flash_compile_eager_chunked_ce' not in old_train
