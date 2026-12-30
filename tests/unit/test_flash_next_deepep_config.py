"""Isolate the Flash-Next DeepEP research recipe from the measured baseline."""
from dataclasses import replace
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'configs' / 'run'


def test_deepep_candidate_changes_only_dispatcher_and_fingerprint():
    base = load_run_settings(RUN / 'flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    candidate = load_run_settings(RUN / 'flash_next_16gpu_2k_frozen_engram_bucketed_ga4_deepep_diagnostic.toml')
    assert candidate == replace(base, train=replace(base.train, moe_flex_dispatcher='deepep'))
    assert base.train.moe_flex_dispatcher is None and candidate.fingerprint != base.fingerprint
    assert candidate.model.freeze_ngram_embeddings and candidate.model.trainable == 'all'
    assert candidate.train.precision == 'bf16' and candidate.train.fp8 is None
    assert candidate.train.cpu_optimizer_bucket_bytes == 3 * 1024**3
    assert candidate.train.activation_recompute and candidate.train.micro_batch_size == 1
    assert candidate.gradient_accumulation(candidate.ordinary_dp_size(16)) == 4
    assert (candidate.parallel.tp, candidate.parallel.pp, candidate.parallel.cp,
            candidate.parallel.ep, candidate.parallel.etp) == (1, 1, 1, 8, 1)
    assert candidate.train.qsa_kl_weight == base.train.qsa_kl_weight
    assert candidate.train.mtp_loss_weight == base.train.mtp_loss_weight


def test_invalid_dispatcher_is_rejected():
    candidate = load_run_settings(RUN / 'flash_next_16gpu_2k_frozen_engram_bucketed_ga4_deepep_diagnostic.toml')
    with pytest.raises(ValueError, match='moe_flex_dispatcher'):
        replace(candidate, train=replace(candidate.train, moe_flex_dispatcher='unsupported')).validate()
