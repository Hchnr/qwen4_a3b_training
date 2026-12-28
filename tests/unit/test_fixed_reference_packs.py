"""Exercise the same full Action58 pack list across the two ordinary DP topologies."""

import hashlib
import json
from copy import deepcopy

import pytest

from qwen_sft.config import SFTSettings
from qwen_sft.data.loader import Fetched, TransactionalLoader
from qwen_sft.data.reference_packs import FixedReferencePackLoader
from qwen_sft.data.schedule import SourceSchedule
from tools.audit_training_run import _read_batches
from tools.compare_performance import _compare_inputs, _trace_rows

SCHEDULE = SourceSchedule([1, 1, 1], seed=42, mode="fixed", fixed_sources=(0, 2, 1))
SFT = SFTSettings(packing=True, fixed_length_padding=True, pack_token_budget=32)


def make_loader(dp_rank, dp_size, *, wrap=True):
    def fetch(c):
        digest = hashlib.sha256(f"{c.source}/{c.index}".encode()).hexdigest()
        n = 5 + (c.source + c.index) % 7
        trace = dict(grid=[[1, 2, 2]], camera_valid=[True], action_rows=1, action_scalars=1, state_dims=1,
                     sequence_length=n, vision_tokens=1, supervised_tokens=2,
                     input_ids_hash=digest, labels_hash=digest, mask_hash=digest, pixels_hash=digest)
        return Fetched((c.source, c.index), digest, 0, trace, token_count=n)

    def collate(samples):
        keys = tuple(s.key for s in samples)
        digest = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
        n = tuple(s.token_count for s in samples)
        widths = tuple((v + 3) // 4 * 4 for v in n)
        tail = (32 - sum(widths),) if sum(widths) < 32 else ()
        k = len(samples)
        trace = dict(grid=[[1, 2, 2]] * k, camera_valid=[True], action_rows=k, action_scalars=k, state_dims=k,
                     input_ids_hash=digest, labels_hash=digest, mask_hash=digest, pixels_hash=digest,
                     num_questions=k, segment_lengths=widths+tail, logical_segment_lengths=n+tail,
                     sequence_length=sum(n), physical_sequence_length=32, padding_tokens=32-sum(n),
                     supervised_tokens=k*2, vision_tokens=k)
        return keys, trace

    lanes = [TransactionalLoader(SCHEDULE, [[(i*3, 3) for i in range(16)]] * 3, fetch, dp_rank=r, dp_size=8,
                                 grad_accumulation=4, fingerprints={"test": "fixed"}, pack_token_budget=32,
                                 pack_segment_alignment=4, collate=collate)
             for r in range(dp_rank, 8, dp_size)]
    return FixedReferencePackLoader(lanes, dp_rank=dp_rank, dp_size=dp_size) if wrap else lanes[0]


def run_step(loader, step):
    batches = [next(loader) for _ in range(loader.grad_accumulation)]
    pending = loader.pending
    records = loader.commit_update(step)
    assert pending == records
    return [r.to_record() for r in records], batches


def test_eight_native_streams_form_identical_updates_and_survive_restart(tmp_path):
    runs = {}
    for dp, reference in ((8, False), (8, True), (4, True)):
        steps = [[] for _ in range(5)]
        for rank in range(dp):
            loader = make_loader(rank, dp, wrap=reference)
            for i, step_packs in enumerate(steps, 1):
                rows, batches = run_step(loader, i)
                if i == 2:
                    state = loader.save_state()
                    next(loader)  # Roll back a partly consumed new update.
                    with pytest.raises(RuntimeError):
                        loader.save_state()
                    loader.close()
                    loader = make_loader(rank, dp, wrap=reference)
                    loader.restore_state(json.loads(json.dumps(state)))
                    assert state == loader.save_state()
                for row, batch in zip(rows, batches, strict=True):
                    assert row["rank"] == rank
                    physical_slot = row.pop("global_id")
                    ref_rank = row.pop("reference_dp_rank") if reference else rank
                    ref_slot = row.pop("reference_global_id") if reference else physical_slot
                    assert (ref_slot, ref_rank) == divmod(physical_slot*dp + rank, 8)
                    assert [s["key"] for s in row["samples"]] == list(batch)
                    assert all(s["rank"] == ref_rank for s in row["samples"])
                    del row["rank"]
                    step_packs.append((ref_rank, ref_slot, json.dumps(row, sort_keys=True)))
            loader.close()
        assert all(len(step) == 32 for step in steps)
        runs[dp, reference] = [sorted(step) for step in steps]
    assert runs[8, False] == runs[8, True] == runs[4, True]

    loader = make_loader(1, 4)
    run_step(loader, 1)
    state = loader.save_state()
    loader.close()
    for change in ("wrong-rank", "swapped-streams", "step", "wrong-layout"):
        modified = deepcopy(state)
        if change == "wrong-rank":
            modified["dp_rank"] = 0
        elif change == "swapped-streams":
            modified["streams"].reverse()
        elif change == "step":
            modified["streams"][1]["iteration"] = 0
        elif change == "wrong-layout":
            modified["dp_size"] = 8
        loader = make_loader(1, 4)
        with pytest.raises(ValueError):
            loader.restore_state(modified)
        loader.close()


def test_reference_trace_audit_checks_each_admission_and_canonical_sample(tmp_path):
    results = []
    for dp in (8, 4):
        run = tmp_path / f"dp{dp}"
        (run / "trace").mkdir(parents=True)
        ga = 32 // dp
        for rank in range(dp):
            loader = make_loader(rank, dp)
            with (run / "trace" / f"dp_rank_{rank:05d}.jsonl").open("w") as stream:
                for step in range(1, 4):
                    rows, _ = run_step(loader, step)
                    for row in rows:
                        row.update(iteration=step, optimizer_step=step, vision_forwards=ga,
                                   loss=1., grad_norm=.1, lr=.01, cuda_peak_allocated=100, cuda_peak_reserved=120)
                        stream.write(json.dumps(row)+"\n")
            loader.close()
        _read_batches(run, SCHEDULE, 3*ga, dp, ga, False, SFT, segment_alignment=4, reference_dp=8)
        rows = _trace_rows(run, dp, ga, 3, samples_per_microbatch=None, pack_token_budget=32,
                           segment_alignment=4, reference_dp=8)
        report = dict(backend="megatron", world_size=8, ordinary_dp=dp, gradient_accumulation=ga,
                      global_batch_size=32, steps=3, megatron_revision="same", packages={}, code_sha256="same",
                      steady={"supervised_tokens_per_second":1000.})
        settings = dict(data={"fixed_pack_reference_dp":8}, parallel={"cp":8//dp})
        results.append((report, {"settings":settings}, rows))
    compared = _compare_inputs(*results)
    assert compared["same_workload"] and compared["compared_microbatches"] == 96
    assert compared["steady_supervised_speedup"] == 1.
    results[1][2][0, 1]["pixels_hash"] = "1"*64
    assert not _compare_inputs(*results)["same_workload"]
    path = run / "trace" / "dp_rank_00000.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for corrupt, reason in [("reference_global_id", "reference"), ("nested", "rank")]:
        bad = deepcopy(rows)
        if corrupt == "nested":
            bad[1]["samples"][0]["rank"] = 0
        else:
            bad[1][corrupt] += 1
        path.write_text("".join(json.dumps(r)+"\n" for r in bad))
        with pytest.raises(ValueError, match=reason):
            _read_batches(run, SCHEDULE, 3*ga, dp, ga, False, SFT, segment_alignment=4, reference_dp=8)
