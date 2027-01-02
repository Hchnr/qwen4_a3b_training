"""Runtime ordering, loader cursor and MFU must agree on original pack IDs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from qwen_sft.data import bfd
from qwen_sft.data import packed_qsa_order as order
from qwen_sft.data.loader import Fetched
from qwen_sft.megatron.mfu import dialogue_geometry


@pytest.fixture
def original():
    # Use the first three steps of a synthetic, in-memory BFDPlan. File authentication
    # is exercised separately by open_bfd_plan tests and is never bypassed on disk.
    rows, offsets = [], [0]
    for i in range(3 * 896):
        first = 16000 + i * 127 % 15000
        second = 33792 - first - (1024 if i % 2 == 0 else 0)
        rows.extend([(0, len(rows), first, 1), (0, len(rows) + 1, second, 1)])
        if i % 2 == 0:
            rows.append((1, len(rows), 1024, 0))
        offsets.append(len(rows))
    meta = dict(epochs=[1267] * 3, updates=3801, dp_size=128, accumulation=7,
                budget=33792, segment_alignment=1, require_vision=True)
    return bfd.BFDPlan(meta, order.PLAN_SHA256, np.asarray(rows), np.asarray(offsets))


def test_order_preserves_each_step_and_requires_pinned_layout(original, tmp_path):
    plan = original.with_balanced_packs(tmp_path)
    assert plan.sha256 == original.sha256 and plan.docs is original.docs and plan.offsets is original.offsets
    assert plan.order_version == order.ORDER_VERSION
    assert original.order_version is None
    for step in (1, 2, 3):
        expected = order.pack_order(original, step)
        assert sorted(expected) == list(range((step - 1) * 896, step * 896))
        assert list(expected) != sorted(expected)
        for start in range(0, 896, 8):
            count = sum(any(original.docs[original.offsets[p]:original.offsets[p+1], 0])
                        for p in expected[start:start+8])
            assert 1 <= count <= 6
        with ThreadPoolExecutor(max_workers=4) as pool:
            got = tuple(pool.map(lambda i: plan.pack_index((step - 1) * 7 + i // 128, i % 128), range(896)))
        assert got == expected
    for bad in [replace(original, sha256="0" * 64), replace(original, meta=original.meta | {"dp_size": 64})]:
        with pytest.raises(ValueError, match="verified balanced"):
            bad.with_balanced_packs(tmp_path)
    for args in ((-1, 0), (0, -1), (0, 128), (3801 * 7, 0)):
        with pytest.raises(ValueError):
            plan.pack_index(*args)


def loader(plan, **kw):
    def fetch(source, doc):
        src, _, length, image = map(int, plan.docs[doc])
        assert src == source
        grid = [[1, 2, 2]] if image else []
        batch = SimpleNamespace(lengths=SimpleNamespace(physical=length), image_grid_thw=np.zeros((image, 3)))
        trace = dict(sequence_length=length, vision_tokens=image, grid=grid, supervised_tokens=1)
        return Fetched(batch, str(doc), 0, trace, length)

    def collate(samples):
        lengths = [s.token_count for s in samples]
        vision = sum(s.trace["vision_tokens"] for s in samples)
        batch = SimpleNamespace(input_ids=np.zeros((1, 33792)), image_grid_thw=np.zeros((vision, 3)))
        return batch, dict(segment_lengths=lengths, num_questions=len(lengths), sequence_length=sum(lengths),
                           physical_sequence_length=33792, padding_tokens=0, vision_tokens=vision,
                           supervised_tokens=len(lengths))

    return bfd.BFDLoader(plan, dp_rank=0, fetch=fetch, collate=collate, **kw)


@pytest.mark.parametrize("collate", [True, False])
def test_prefetch_resume_and_tp_replica_keep_logical_slots_and_physical_pack_ids(original, tmp_path, collate):
    plan = original.with_balanced_packs(tmp_path)
    active = loader(plan, workers=2, prefetch=3, prefetch_collate=collate)
    resumed, replica, plain = loader(plan), loader(plan), loader(original)
    try:
        for slot in range(14):
            next(active)
            record = active.pending[-1]
            physical = plan.pack_index(slot, 0)
            assert record.global_id == slot and record.trace["bfd_pack"] == physical
            assert record.trace["bfd_order_version"] == order.ORDER_VERSION
            assert record.candidate.position == original.offsets[physical]
            assert [s.candidate.index for s in record.samples] == original.pack(*divmod(physical, 128))[:, 1].tolist()
            if slot == 0:
                with pytest.raises(ValueError, match="broadcast"):
                    replica.stage_replica(replace(record, trace=record.trace | {"bfd_pack": (physical + 1) % 896}))
                with pytest.raises(ValueError, match="broadcast"):
                    replica.stage_replica(replace(record, trace=record.trace | {"bfd_order_version": "other"}))
            replica.stage_replica(record)
            if slot >= 7:
                next(resumed)
                assert record == resumed.pending[-1]
            if slot % 7 == 6:
                step = slot // 7 + 1
                assert replica.commit_update(step) == active.commit_update(step)
                if step == 1:
                    state = active.save_state()
                    assert state["order_version"] == order.ORDER_VERSION
                    assert state["plan_sha256"] == original.sha256
                    with pytest.raises(ValueError, match="resume cursor"):
                        plain.restore_state(state)
                    with pytest.raises(ValueError, match="resume cursor"):
                        resumed.restore_state(state | {"order_version": "other"})
                    resumed.restore_state(state)
    finally:
        for obj in (active, resumed, replica, plain):
            obj.close()


def test_mfu_uses_registered_plan_or_verified_cached_replay(original, tmp_path, monkeypatch):
    plan = original.with_balanced_packs(tmp_path)
    data = loader(plan)
    try:
        for _ in range(7):
            next(data)
        rows = [r.to_record() | dict(iteration=1, optimizer_step=1) for r in data.commit_update(1)]
    finally:
        data.close()
    snapshot = dict(gradient_accumulation=7, world_size=128, settings=dict(
        data=dict(dialogue=dict(plan=str(tmp_path), plan_sha256=original.sha256)),
        train=dict(balance_dialogue_packs=True), sft=dict(pack_token_budget=33792, max_sequence_length=32768)))
    # The online path must not open any files even though this path has no plan on disk.
    geometry = dialogue_geometry(rows, snapshot)
    assert geometry["microbatches"] == 7 and geometry["language_positions"] == 7 * 33792
    for bad in ({"bfd_pack": 0}, {"bfd_order_version": "other"}, {"bfd_plan_sha256": "other"}):
        with pytest.raises(ValueError, match="pinned pack"):
            dialogue_geometry([rows[0] | bad, *rows[1:]], snapshot)
    with pytest.raises(ValueError, match="topology"):
        order.trace_pack_index(tmp_path, original.sha256, 64, 7)

    calls = []
    def reopen(path, **kwargs):
        assert kwargs["expected_sha256"] == original.sha256
        calls.append(path)
        return original

    monkeypatch.setattr(bfd, "read_bfd_plan_manifest", lambda *a, **kw: ({"identity": {}}, original.sha256))
    monkeypatch.setattr(bfd, "open_bfd_plan", reopen)
    other = tmp_path / "offline"
    snapshot["settings"]["data"]["dialogue"]["plan"] = str(other)
    try:
        for _ in range(2):
            assert dialogue_geometry(rows, snapshot) == geometry
        assert calls == [other]
    finally:
        order._replay_pack_index.cache_clear()
