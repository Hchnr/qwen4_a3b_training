import numpy as np
import pytest

from qwen_sft.data.loader import Fetched, TransactionalLoader
from qwen_sft.data.schedule import EpisodeSharder, SourceSchedule
from qwen_sft.data.text_packing import PackedTextSharder, packing_order


def test_lookahead_fills_gaps_without_splitting_or_losing_records():
    lengths = [6, 6, 4, 4]
    assert packing_order(range(4), lengths, 10, 4) == (0, 2, 1, 3)
    assert packing_order(range(4), lengths, 10, 1) == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="does not fit"):
        packing_order([0], [11], 10, 4)


def test_reordering_preserves_every_rank_shard_and_epoch():
    rng = np.random.default_rng(42)
    lengths = rng.integers(1, 33, 513)
    blocks = np.column_stack((np.arange(len(lengths)), np.ones(len(lengths), dtype=np.int64)))
    base = EpisodeSharder(blocks, seed=42, total_streams=4)
    packed = PackedTextSharder(base, lengths, 64, 16)
    for epoch in range(2):
        combined = []
        for rank in range(4):
            count = base.stream_length(epoch, rank)
            expected = [base.index_at(epoch, rank, i) for i in range(count)]
            actual = [packed.index_at(epoch, rank, i) for i in range(count)]
            assert sorted(actual) == sorted(expected)
            assert actual[0] == expected[0]
            assert actual == [packed.index_at(epoch, rank, i) for i in range(count)]
            combined.extend(actual)
        assert sorted(combined) == list(range(len(lengths)))
    with pytest.raises(IndexError):
        packed.index_at(0, 0, -1)


def test_prefetch_and_committed_resume_preserve_packed_sample_identity():
    lengths = np.random.default_rng(7).integers(2, 20, 512)
    blocks = np.column_stack((np.arange(len(lengths)), np.ones(len(lengths), dtype=np.int64)))

    def make(workers):
        def fetch(candidate):
            size = int(lengths[candidate.index])
            return Fetched((candidate.index, size), f"{candidate.epoch}:{candidate.index}",
                           0, {}, size)

        instance = TransactionalLoader(
            SourceSchedule([1], seed=42, mode="weighted"), [blocks], fetch,
            dp_rank=0, dp_size=2, grad_accumulation=2, fingerprints={"packing": 16},
            physical_workers=workers, prefetch_limit=8 if workers else 0,
            pack_token_budget=64,
            collate=lambda samples: (tuple(s.batch for s in samples), {}),
        )
        instance._sharders[0] = PackedTextSharder(instance._sharders[0], lengths, 64, 16)
        return instance

    baseline, threaded = make(0), make(2)
    try:
        for iteration in (1, 2):
            assert [next(baseline) for _ in range(2)] == [next(threaded) for _ in range(2)]
            assert baseline.commit_update(iteration) == threaded.commit_update(iteration)
        state = threaded.save_state()
        resumed = make(2)
        try:
            resumed.restore_state(state)
            for iteration in (3, 4, 5):
                a = [next(baseline) for _ in range(2)]
                b = [next(resumed) for _ in range(2)]
                assert a == b
                assert all(sum(size for _, size in pack) <= 64 for pack in a)
                assert baseline.commit_update(iteration) == resumed.commit_update(iteration)
            assert baseline.save_state() == resumed.save_state()
        finally:
            resumed.close()
    finally:
        baseline.close()
        threaded.close()
