from dataclasses import replace
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings


ROOT = Path(__file__).resolve().parents[2]


def test_bucket_is_opt_in_frozen_only_and_fingerprinted():
    base = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram.toml')
    bucketed = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    assert base.train.cpu_optimizer_bucket_bytes is None
    assert bucketed.train.cpu_optimizer_bucket_bytes == 3 * 1024 ** 3
    assert not bucketed.train.cpu_optimizer_pageable_master
    assert base.fingerprint != bucketed.fingerprint
    pageable = replace(bucketed, train=replace(bucketed.train, cpu_optimizer_pageable_master=True))
    pageable.validate()
    assert pageable.fingerprint != bucketed.fingerprint
    with pytest.raises(ValueError, match='frozen Flash-Next'):
        replace(bucketed, model=replace(bucketed.model, freeze_ngram_embeddings=False)).validate()


@pytest.mark.parametrize('value', [0, -4, 3, True, 1.5])
def test_bucket_bytes_rejects_invalid_values(value):
    settings = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram.toml')
    with pytest.raises(ValueError, match='bucket_bytes'):
        replace(settings, train=replace(settings.train, cpu_optimizer_bucket_bytes=value)).validate()


@pytest.mark.parametrize('value', [float('nan'), float('inf'), 0., -1.])
def test_bucket_requires_finite_positive_clip(value):
    settings = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    with pytest.raises(ValueError, match='finite positive global clipping'):
        replace(settings, train=replace(settings.train, clip_grad=value)).validate()


def test_bucket_run_rejects_disabling_checkpoint(monkeypatch, tmp_path):
    import sys
    from qwen_sft import train

    monkeypatch.setattr(sys, 'argv', ['train', '--config',
                                    str(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml'),
                                    '--out', str(tmp_path / 'out'), '--validate-config', '--no-checkpoint'])
    with pytest.raises(ValueError, match='requires checkpoint and progress output'):
        train.main()


def test_overlap_is_opt_in_fingerprinted_and_requires_pinned_bounded_optimizer():
    base = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    overlap = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_ga4_overlap_diagnostic.toml')
    assert not base.train.flash_cpu_adamw_overlap
    assert overlap.train.flash_cpu_adamw_overlap
    assert overlap.train.cpu_optimizer_bucket_bytes == 1024 ** 3
    assert base.fingerprint != overlap.fingerprint
    with pytest.raises(ValueError, match='bounded optimizer and pinned masters'):
        replace(overlap, train=replace(overlap.train, cpu_optimizer_pageable_master=True)).validate()
    with pytest.raises(ValueError, match='bounded optimizer and pinned masters'):
        replace(overlap, train=replace(overlap.train, cpu_optimizer_bucket_bytes=None)).validate()


def test_overlap_run_rejects_checkpoint_enabled(monkeypatch, tmp_path):
    import sys
    from qwen_sft import train

    monkeypatch.setattr(sys, 'argv', ['train', '--config',
                                    str(ROOT / 'configs/run/flash_next_16gpu_2k_ga4_overlap_diagnostic.toml'),
                                    '--out', str(tmp_path / 'out'), '--validate-config'])
    with pytest.raises(ValueError, match='experimental CPU AdamW overlap requires'):
        train.main()
