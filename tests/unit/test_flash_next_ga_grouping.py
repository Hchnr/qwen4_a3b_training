"""Packing identity must not depend on how many batches an update accumulates."""
from dataclasses import replace

import pytest

from qwen_sft.data.loader import Fetched, TransactionalLoader
from qwen_sft.data.schedule import SourceSchedule


def _loader(rank, ga):
    def fetch(candidate):
        length = (3, 5, 2, 7, 4)[candidate.global_id % 5]
        return Fetched((candidate.source, candidate.index, candidate.seed),
                       f'{candidate.source}/{candidate.index}', 0,
                       {'pixels_hash': f'{candidate.seed:016x}'}, token_count=length)
    def pack(samples):
        return tuple(item.batch for item in samples), {'sample_count': len(samples)}
    return TransactionalLoader(SourceSchedule([1, 1, 1], seed=17, mode='fixed', fixed_sources=[0, 1, 2]),
                               [[(i, 1) for i in range(32)] for _ in range(3)], fetch,
                               dp_rank=rank, dp_size=16, grad_accumulation=ga,
                               fingerprints={'data': 'synthetic-fixed'}, pack_token_budget=10, collate=pack)


def _prefix(rank, ga):
    loader = _loader(rank, ga)
    records, values = [], []
    try:
        for iteration in range(1, 16 // ga + 1):
            values.extend(next(loader) for _ in range(ga))
            records.extend(item.to_record() for item in loader.commit_update(iteration))
        state = loader.save_state()
    finally:
        loader.close()
    return values, records, state


@pytest.mark.parametrize('rank', [0, 7, 8, 15])
def test_variable_packing_prefix_and_rank_sharding_are_invariant_to_ga(rank):
    baseline_values, baseline_records, _ = _prefix(rank, 1)
    for ga in (2, 4, 8, 16):
        values, records, state = _prefix(rank, ga)
        assert values == baseline_values and records == baseline_records
        assert state['committed_global_id'] == 15 and state['iteration'] == 16 // ga
        other = _loader(rank, 1)
        try:
            with pytest.raises(ValueError, match='loader state differs'):
                other.restore_state(state)
        finally:
            other.close()


def test_ga_sweep_configs_only_change_global_batch():
    from pathlib import Path
    from qwen_sft.config import load_run_settings
    root = Path(__file__).resolve().parents[2] / 'configs/run'
    base = load_run_settings(root / 'flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml')
    assert base.gradient_accumulation(16) == 1
    for ga in (2, 4, 8, 16):
        cfg = load_run_settings(root / f'flash_next_16gpu_2k_frozen_engram_bucketed_ga{ga}_diagnostic.toml')
        assert cfg == replace(base, train=replace(base.train, global_batch_size=16 * ga))
        assert cfg.gradient_accumulation(16) == ga
        assert cfg.fingerprint != base.fingerprint
