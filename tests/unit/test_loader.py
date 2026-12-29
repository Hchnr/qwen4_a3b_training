import copy
import json
import time
from collections import Counter
from dataclasses import replace
from threading import Barrier

import numpy as np
import pytest

from qwen_sft.data.loader import Fetched, SkipCandidate, TransactionalLoader
from qwen_sft.data.schedule import EpisodeSharder, SourceSchedule, stable_seed


def spans(count):
    start = 0
    blocks = []
    for block in range(count):
        length = block % 3 + 1
        blocks.append((start, length))
        start += length
    return blocks


@pytest.mark.parametrize("dp_size", [1, 8, 32, 192])
def test_block_partition_matches_legacy(dp_size):
    blocks = spans(399)
    sharder = EpisodeSharder(blocks, seed=42, total_streams=dp_size)
    for epoch in (0, 1, 13):
        order = sorted(range(len(blocks)), key=lambda index: stable_seed("action-block", 42, epoch, index))
        seen = set()
        for rank in range(dp_size):
            block_ids = sharder.block_ids(epoch, rank)
            assert block_ids and not seen.intersection(block_ids)
            seen.update(block_ids)
            indices = [
                index for block in order[rank::dp_size]
                for index in range(blocks[block][0], sum(blocks[block]))
            ]
            assert [sharder.index_at(epoch, rank, pos) for pos in range(sharder.stream_length(epoch, rank))] == indices
        assert seen == set(range(len(blocks)))


def test_rejects_missing_episode_stream():
    with pytest.raises(ValueError, match="cannot populate"):
        EpisodeSharder(spans(7), seed=42, total_streams=8)


def test_compact_episode_spans_preserve_assignment_and_checkpoint_identity():
    raw = spans(24)
    compact = np.asarray(raw, dtype="<i8")
    sharder = EpisodeSharder(compact, seed=42, total_streams=8)
    assert np.shares_memory(compact, sharder.blocks) and not sharder.blocks.flags.writeable
    tuples = loader(source_blocks=[raw] * 3)
    arrays = loader(source_blocks=[compact] * 3)
    assert arrays.save_state() == tuples.save_state()
    assert consume(arrays, 1, 10) == consume(tuples, 1, 10)
    assert arrays.save_state() == tuples.save_state()


def fake_fetch(candidate):
    if (candidate.source + candidate.index + candidate.epoch) % 11 == 0:
        raise SkipCandidate("decode_error")
    # Some futures complete out of order.
    if candidate.global_id % 17 == 0:
        time.sleep(0.001)
    seed = candidate.seed
    return Fetched(
        (candidate.source, candidate.index, candidate.epoch),
        f"{candidate.source}/{candidate.index}/{candidate.epoch}",
        seed % 9,
        {"pixels_hash": f"{seed:016x}"},
    )


def loader(**overrides):
    config = {
        "schedule": SourceSchedule([10, 3, 5], seed=42),
        "source_blocks": [spans(24)] * 3,
        "dp_rank": 1,
        "dp_size": 2,
        "logical_workers": [2, 0, 1],
        "grad_accumulation": 3,
        "fingerprints": {"manifest": "test", "model": "test"},
        "execution": {"format": "act128-v1", "clock": "causal_first"},
        "max_candidate_skips": 10,
        "fetch": fake_fetch,
    }
    return TransactionalLoader(**(config | overrides))


def consume(instance, first, last):
    trace = []
    for iteration in range(first, last + 1):
        for _ in range(3):
            next(instance)
        trace.extend(record.to_record() for record in instance.commit_update(iteration))
    return trace


def test_prefetch_and_restart_produce_same_first_300_slots():
    baseline = loader()
    expected = consume(baseline, 1, 100)
    baseline.close()
    for workers, prefetch in [(2, 2), (4, 8), (16, 8)]:
        before = loader(physical_workers=workers, prefetch_limit=prefetch)
        first = consume(before, 1, 20)
        saved = json.loads(json.dumps(before.save_state()))
        assert saved["committed_global_id"] == 59
        assert saved["skip_watermark"] == sum(len(record["skips"]) for record in first)
        assert saved["skip_watermark"] > 0
        # A failed optimizer update leaves both delivered and speculative slots outside the durable state.
        next(before)
        with pytest.raises(RuntimeError, match="optimizer boundary"):
            before.save_state()
        before.close()
        with pytest.raises(RuntimeError, match="closed"):
            next(before)
        restarted = loader()
        restarted.restore_state(saved)
        assert restarted.save_state() == saved
        assert first + consume(restarted, 21, 100) == expected
        restarted.close()


def test_packs_commit_every_sample_cursor_and_resume_prefetch_in_slot_order():
    def pack(samples):
        return tuple(sample.batch for sample in samples), {}

    def consume_packs(instance, first, last):
        rows = []
        for step in range(first, last + 1):
            for _ in range(3):
                assert len(next(instance)) == 2
            rows.extend(item.to_record() for item in instance.commit_update(step))
        return rows

    baseline = loader(samples_per_microbatch=2, collate=pack)
    expected = consume_packs(baseline, 1, 5)
    assert [record["global_id"] for record in expected] == list(range(15))
    assert [sample["global_id"] for record in expected for sample in record["samples"]] == list(range(30))
    baseline.close()

    before = loader(samples_per_microbatch=2, collate=pack, physical_workers=4, prefetch_limit=8)
    first = consume_packs(before, 1, 3)
    state = before.save_state()
    assert state["committed_global_id"] == 8
    assert state["skip_watermark"] == sum(len(sample["skips"]) for row in first for sample in row["samples"])
    before.close()

    resumed = loader(samples_per_microbatch=2, collate=pack)
    resumed.restore_state(state)
    assert first + consume_packs(resumed, 4, 5) == expected
    resumed.close()


def test_variable_packing_retains_lookahead_and_restores_rank_local_sample_position():
    tokens = (4, 3, 6, 1, 3, 6, 5)
    decoded = Counter()

    def fetch(candidate):
        result = fake_fetch(candidate)
        decoded[candidate.global_id] += 1
        return replace(result, batch=candidate.global_id, token_count=tokens[candidate.global_id % len(tokens)])

    def pack(samples):
        return tuple(sample.batch for sample in samples), {"num_questions": len(samples)}

    def run(instance, first, last):
        batches = []
        records = []
        for step in range(first, last + 1):
            batches.extend(next(instance) for _ in range(3))
            records.extend(item.to_record() for item in instance.commit_update(step))
        return batches, records

    settings = dict(fetch=fetch, pack_token_budget=10, collate=pack)
    baseline = loader(**settings)
    try:
        first_batches, first_records = run(baseline, 1, 1)
        assert first_batches == [(0, 1), (2, 3, 4), (5,)]
        assert decoded == dict.fromkeys(range(7), 1)
        state = baseline.save_state()
        assert state["committed_global_id"] == 2
        assert state["committed_sample_global_id"] == 5
        assert state["skip_watermark"] == sum(
            len(sample["skips"]) for row in first_records for sample in row["samples"]
        )
        tail = run(baseline, 2, 4)
        assert tail[0][0][0] == 6
        assert max(decoded.values()) == 1
        final = baseline.save_state()
    finally:
        baseline.close()

    threaded = loader(**settings, physical_workers=4, prefetch_limit=8)
    try:
        assert run(threaded, 1, 1) == (first_batches, first_records)
        assert threaded.save_state() == state
    finally:
        threaded.close()
    resumed = loader(**settings, physical_workers=2, prefetch_limit=2)
    try:
        resumed.restore_state(state)
        assert run(resumed, 2, 4) == tail
        assert resumed.save_state() == final
    finally:
        resumed.close()

    rows = first_records + tail[1]
    flattened = [sample for row in rows for sample in row["samples"]]
    assert [row["global_id"] for row in rows] == list(range(12))
    assert [sample["global_id"] for sample in flattened] == list(range(len(flattened)))
    assert all(sum(tokens[i % len(tokens)] for i in batch) <= 10 for batch in first_batches + tail[0])
    invalid = {key: value for key, value in state.items() if key != "committed_sample_global_id"}
    with pytest.raises(ValueError, match="committed sample position"):
        loader(**settings).restore_state(invalid)
    with pytest.raises(ValueError, match="loader state differs"):
        loader(samples_per_microbatch=2, collate=pack).restore_state(state)


def test_oversize_lookahead_fails_when_it_is_the_next_pack_start():
    def fetch(candidate):
        return Fetched(None, f"window-{candidate.global_id}", 0, token_count=4 if candidate.global_id == 0 else 20)

    instance = loader(
        fetch=fetch, grad_accumulation=1, pack_token_budget=10,
        collate=lambda samples: (len(samples), {}),
    )
    assert next(instance) == 1
    instance.commit_update(1)
    assert instance.save_state()["committed_sample_global_id"] == 0
    with pytest.raises(ValueError, match="window-1.*length 20 exceeds pack token budget 10"):
        next(instance)
    with pytest.raises(RuntimeError, match="open loader"):
        instance.save_state()


def test_commit_requires_exactly_one_successful_ga():
    instance = loader()
    next(instance)
    with pytest.raises(RuntimeError, match="3 consecutive"):
        instance.commit_update(1)
    next(instance)
    next(instance)
    with pytest.raises(RuntimeError, match="awaiting commit"):
        next(instance)
    assert [item.global_id for item in instance.commit_update(1)] == [0, 1, 2]
    with pytest.raises(RuntimeError, match="invalid optimizer iteration"):
        instance.commit_update(1)


def test_rejects_incompatible_or_broken_state_before_beginning_fetch():
    original = loader()
    consume(original, 1, 2)
    state = original.save_state()
    for overrides in (
        {"dp_rank": 0},
        {"dp_size": 1, "dp_rank": 0},
        {"schedule": SourceSchedule([5, 3, 10])},
        {"fingerprints": {"manifest": "updated"}},
        {"execution": {"format": "act128-v2", "clock": "causal_first"}},
    ):
        with pytest.raises(ValueError, match="loader state differs"):
            loader(**overrides).restore_state(state)
    invalid = copy.deepcopy(state)
    invalid["streams"].pop()
    with pytest.raises(ValueError, match="missing logical-stream"):
        loader().restore_state(invalid)
    with pytest.raises(ValueError, match="accumulation boundary"):
        loader().restore_state(state | {"committed_global_id": 7})
    with pytest.raises(ValueError, match="unsupported loader state"):
        loader().restore_state(state | {"schema": 0})
    with pytest.raises(RuntimeError, match="before|precede"):
        original.restore_state(state)


@pytest.mark.parametrize("reason", ["decode_error", "no_target"])
def test_explicit_skip_keeps_source_slot(reason):
    attempts = []

    def fetch(candidate):
        attempts.append(candidate)
        if len(attempts) == 1:
            raise SkipCandidate(reason)
        return Fetched("sample", "test-key", 0)

    instance = loader(fetch=fetch, grad_accumulation=1)
    assert next(instance) == "sample"
    record, = instance.commit_update(1)
    assert record.skips == ((attempts[0], reason),)
    assert attempts[0].source == attempts[1].source
    assert attempts[0].global_id == attempts[1].global_id == 0
    assert record.candidate.position == 1


def test_decode_exhaustion_and_schema_error_abort():
    attempts = []

    def repeated(candidate):
        attempts.append(candidate)
        raise SkipCandidate("decode_error")

    instance = loader(fetch=repeated, max_candidate_skips=2)
    with pytest.raises(RuntimeError, match="skip budget exhausted"):
        next(instance)
    assert len(attempts) == 3 and {attempt.global_id for attempt in attempts} == {0}
    with pytest.raises(RuntimeError, match="open loader"):
        instance.save_state()

    def bad_schema(_):
        raise ValueError("malformed window dimensions")

    instance = loader(fetch=bad_schema)
    with pytest.raises(ValueError, match="malformed window"):
        next(instance)
    with pytest.raises(RuntimeError, match="closed"):
        next(instance)


def test_coverage_and_fixed_are_isolated_from_weighted_schedule():
    coverage = SourceSchedule([4, 7, 3], mode="coverage")
    assert [coverage.source_at(slot) for slot in range(3)] == [0, 1, 2]
    with pytest.raises(StopIteration):
        coverage.source_at(3)

    fixed = SourceSchedule([4, 7, 3], mode="fixed", fixed_sources=[1])
    instance = loader(schedule=fixed, fetch=lambda candidate: Fetched(candidate.index, "test-key", 0))
    first_three = [next(instance) for _ in range(3)]
    instance.commit_update(1)
    assert first_three == [next(instance) for _ in range(3)] == [first_three[0]] * 3
    with pytest.raises(ValueError, match="wall-clock"):
        loader(wall_clock_replacement=True)


def test_fixed_lookahead_prepares_multiple_slots_of_the_same_stream():
    ready = Barrier(2, timeout=5)

    def fetch(candidate):
        if candidate.global_id < 2:
            ready.wait()
        return Fetched(candidate.index, "test-key", 0)

    instance = loader(
        schedule=SourceSchedule([4, 7, 3], mode="fixed", fixed_sources=[1]),
        fetch=fetch, physical_workers=2, prefetch_limit=4,
    )
    try:
        records = consume(instance, 1, 1)
        assert [record["global_id"] for record in records] == [0, 1, 2]
        assert all((record["epoch"], record["position"]) == (0, 0) for record in records)
        assert len({record["index"] for record in records}) == 1
    finally:
        instance.close()


def test_fixed_advance_same_sources_packs_and_resumes_without_repeating_position():
    schedule = SourceSchedule([4, 7, 3], mode="fixed_advance", fixed_sources=[2, 0, 1])
    assert [schedule.source_at(i) for i in range(6)] == [2, 0, 1, 2, 0, 1]

    def fetch(candidate):
        return Fetched((candidate.source, candidate.index),
                       f"{candidate.source}/{candidate.index}/{candidate.epoch}", 0,
                       token_count=4)

    def pack(samples):
        return tuple(sample.batch for sample in samples), {"tokens": sum(s.token_count for s in samples)}

    def run(instance, first, last):
        output = []
        for step in range(first, last + 1):
            for _ in range(3):
                batch = next(instance)
                assert len(batch) == 2  # each complete sample is preserved; 2*4 <= 8
            output.extend(item.to_record() for item in instance.commit_update(step))
        return output

    args = dict(schedule=schedule, fetch=fetch, source_blocks={i: spans(24) for i in range(3)},
                pack_token_budget=8, collate=pack, max_candidate_skips=0)
    serial = loader(**args)
    expected = run(serial, 1, 8)
    serial.close()
    samples = [sample for record in expected for sample in record["samples"]]
    for source in range(3):
        workers = {sample["worker"] for sample in samples if sample["source"] == source}
        for worker in workers:
            positions = [sample["position"] for sample in samples
                         if sample["source"] == source and sample["worker"] == worker]
            assert positions == list(range(len(positions)))
        assert len({sample["index"] for sample in samples if sample["source"] == source}) > 1

    threaded = loader(**args, physical_workers=2, prefetch_limit=4)
    first = run(threaded, 1, 3)
    snapshot = json.loads(json.dumps(threaded.save_state()))
    threaded.close()
    resumed = loader(**args, physical_workers=2, prefetch_limit=4)
    resumed.restore_state(snapshot)
    assert first + run(resumed, 4, 8) == expected
    resumed.close()


def test_fixed_advance_rejects_oversize_without_truncation():
    instance = loader(
        schedule=SourceSchedule([4, 7, 3], mode="fixed_advance", fixed_sources=[1]),
        fetch=lambda candidate: Fetched("whole-sample", "sample", 0, token_count=9),
        pack_token_budget=8, collate=lambda samples: (samples, {}), max_candidate_skips=0,
    )
    try:
        with pytest.raises(ValueError, match="exceeds pack token budget"):
            next(instance)
    finally:
        instance.close()


def test_fixed_advance_rejects_skip_budget_and_does_not_skip_fetch_failure():
    schedule = SourceSchedule([4, 7, 3], mode="fixed_advance", fixed_sources=[1])
    def failed_fetch(candidate):
        raise SkipCandidate("missing_media")
    with pytest.raises(ValueError, match="zero candidate skip budget"):
        loader(schedule=schedule, fetch=failed_fetch, max_candidate_skips=1)
    instance = loader(schedule=schedule, fetch=failed_fetch, max_candidate_skips=0)
    try:
        with pytest.raises(RuntimeError, match="candidate skip budget exhausted \\(missing_media\\)"):
            next(instance)
        assert instance.pending == ()
    finally:
        instance.close()


def test_fixed_advance_world16_shards_and_restarts_across_epoch():
    schedule = SourceSchedule([4, 7, 3], mode="fixed_advance", fixed_sources=[2, 0, 1])
    def fetch(candidate):
        return Fetched((candidate.source, candidate.index),
                       f"{candidate.source}/{candidate.index}/{candidate.epoch}", 0,
                       token_count=4)
    def pack(samples):
        return tuple(sample.batch for sample in samples), {}
    def run(instance, first, last):
        rows = []
        for step in range(first, last + 1):
            for _ in range(3):
                assert len(next(instance)) == 2
            rows.extend(record.to_record() for record in instance.commit_update(step))
        return [sample for row in rows for sample in row['samples']]
    all_samples = []
    for rank in range(16):
        args = dict(schedule=schedule, fetch=fetch, source_blocks={i: spans(64) for i in range(3)},
                    dp_rank=rank, dp_size=16, logical_workers=[0, 0, 0],
                    pack_token_budget=8, collate=pack, max_candidate_skips=0)
        original = loader(**args)
        first = run(original, 1, 4)
        state = original.save_state()
        tail = run(original, 5, 9)
        original.close()
        resumed = loader(**args)
        resumed.restore_state(state)
        assert run(resumed, 5, 9) == tail
        resumed.close()
        all_samples.extend(first + tail)
    seen = {}
    for sample in all_samples:
        identity = (sample['source'], sample['epoch'], sample['index'])
        assert identity not in seen, (identity, seen.get(identity), sample['rank'])
        seen[identity] = sample['rank']
    assert max(sample['epoch'] for sample in all_samples) >= 1


def test_fixed_advance_epoch_is_per_rank_and_cross_epoch_repeats_are_possible():
    # A long episode at rank 4 and single-window episodes elsewhere make a
    # fast rank enter epoch 1 while rank 4 is still consuming epoch 0.
    blocks = [(0, 40), *((39 + i, 1) for i in range(1, 16))]
    schedule = SourceSchedule([1], seed=42, mode="fixed_advance", fixed_sources=[0])
    def fetch(candidate):
        return Fetched(candidate, f"{candidate.epoch}:{candidate.index}", 0)
    by_rank = []
    for rank in range(16):
        instance = TransactionalLoader(schedule, {0: blocks}, fetch, dp_rank=rank, dp_size=16,
                                       grad_accumulation=1, fingerprints={'data': 'synthetic'})
        first = next(instance)
        instance.commit_update(1)
        second = next(instance)
        instance.commit_update(2)
        instance.close()
        by_rank.append((first, second))
    assert (by_rank[4][0].epoch, by_rank[4][0].index) == (0, 0)
    assert (by_rank[3][1].epoch, by_rank[3][1].index) == (1, 0)
    assert by_rank[4][1].epoch == 0
