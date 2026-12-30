from dataclasses import replace
from pathlib import Path

from qwen_sft.config import load_run_settings


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'configs/run'


def test_weighted_flash_next_2k_frozen_config_is_a_scoped_override():
    existing = load_run_settings(RUNS / 'flash_next_16gpu_weighted.toml')
    candidate = load_run_settings(RUNS / 'flash_next_16gpu_2k_weighted_frozen_engram.toml')
    expected = replace(existing,
                       model=replace(existing.model, freeze_ngram_embeddings=True),
                       sft=replace(existing.sft, pack_token_budget=2048),
                       train=replace(existing.train, cpu_optimizer_bucket_bytes=3221225472,
                                     cpu_optimizer_pageable_master=False))
    assert candidate == expected
    assert candidate.data.mode == 'weighted' and candidate.data.fixed_sources == ()
    assert candidate.data.expected_sources == 58
    assert candidate.sft.sequence_length == 2048 and candidate.sft.max_sequence_length == 2048
    assert candidate.train.precision == 'bf16' and candidate.model.freeze_ngram_embeddings
    assert candidate.train.cpu_optimizer_bucket_bytes == 3221225472
    assert candidate.model.trainable == 'all' and not candidate.model.text_only
    assert candidate.train.mtp_loss_weight > 0 and candidate.train.qsa_kl_weight > 0
    assert candidate.gradient_accumulation(16) == 1
    assert candidate.fingerprint != existing.fingerprint


def test_weighted_ga4_changes_only_global_batch():
    base = load_run_settings(RUNS / 'flash_next_16gpu_2k_weighted_frozen_engram.toml')
    ga4 = load_run_settings(RUNS / 'flash_next_16gpu_2k_weighted_frozen_engram_ga4.toml')
    assert ga4 == replace(base, train=replace(base.train, global_batch_size=64))
    assert ga4.gradient_accumulation(16) == 4
    assert ga4.fingerprint != base.fingerprint
