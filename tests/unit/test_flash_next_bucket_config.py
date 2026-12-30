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


def test_overlap_is_default_off_pinned_and_fingerprinted():
    settings = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    assert settings.train.cpu_optimizer_overlap_transfers is False
    same = replace(settings, train=replace(settings.train, cpu_optimizer_overlap_transfers=False))
    assert same.fingerprint == settings.fingerprint
    enabled = replace(settings, train=replace(settings.train, cpu_optimizer_overlap_transfers=True))
    enabled.validate()
    assert enabled.fingerprint != settings.fingerprint
    with pytest.raises(ValueError, match='bounded staging and pinned master'):
        replace(enabled, train=replace(enabled.train, cpu_optimizer_pageable_master=True)).validate()
    with pytest.raises(ValueError, match='bounded staging and pinned master'):
        replace(enabled, train=replace(enabled.train, cpu_optimizer_bucket_bytes=None)).validate()
    for value in (1, None, 'true'):
        with pytest.raises(ValueError, match='must be boolean'):
            replace(settings, train=replace(settings.train, cpu_optimizer_overlap_transfers=value)).validate()


def test_overlap_rejected_outside_local_diagnostic(monkeypatch, tmp_path):
    import sys
    from qwen_sft import train

    settings = load_run_settings(ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    enabled = replace(settings, train=replace(settings.train, cpu_optimizer_overlap_transfers=True))
    monkeypatch.setattr(train, 'load_run_settings', lambda _: enabled)
    monkeypatch.setattr(sys, 'argv', ['train','--config','unused','--out',str(tmp_path/'out'),'--validate-config'])
    with pytest.raises(ValueError, match='restricted to local no-save diagnostics'):
        train.main()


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
