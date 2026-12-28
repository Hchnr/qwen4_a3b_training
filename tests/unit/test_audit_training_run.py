import hashlib
import json

import pytest

from qwen_sft.data.schedule import SourceSchedule
from tools.audit_training_run import audit_training_run


def _run(tmp_path, mode):
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        '[dataloader_train]\ndatasets = [{path = "a.parquet", ratio = 4}, {path = "b.parquet", ratio = 2}]\n',
        encoding="utf-8",
    )
    pairs = b'[["a.parquet",4],["b.parquet",2]]'
    ga = 1 if mode == "coverage" else 2
    snapshot = {
        "world_size": 4, "gradient_accumulation": ga,
        "settings": {
            "parallel": {"tp": 2, "pp": 1, "cp": 1},
            "train": {"train_iters": 2, "micro_batch_size": 1, "global_batch_size": 2 * ga},
            "data": {"mode": mode, "seed": 42, "expected_sources": 2, "expected_ratio_sum": 6,
                     "manifest_toml": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                     "ordered_pairs_sha256": hashlib.sha256(pairs).hexdigest()},
        },
    }
    (tmp_path / "run_config.json").write_text(json.dumps(snapshot), encoding="utf-8")
    (tmp_path / "trace").mkdir()
    schedule = SourceSchedule([4, 2], seed=42, mode=mode)
    for rank in range(2):
        rows = []
        for slot in range(2 * ga):
            step = slot // ga + 1
            row = {
                "rank": rank, "global_id": slot, "source": schedule.source_at(slot), "iteration": step,
                "optimizer_step": step, "key": hashlib.sha256(f"{rank}/{slot}".encode()).hexdigest(),
                "grid": [[1, 2, 2]], "camera_valid": [True], "vision_forwards": ga, "lr": 0.01,
                "loss": 1.0, "grad_norm": 0.5, "state_dims": rank, "action_rows": 1,
                "action_scalars": rank + 1, "supervised_tokens": rank + 2, "vision_tokens": 1,
                "sequence_length": 5, "skips": [{"reason": "no_rows"}] if rank == slot == 0 else [],
            }
            if mode == "weighted":
                row["loss"] = 1.6
                row["local_loss_sum"] = 2.0 if rank == 0 else 6.0
                row["local_loss_tokens"] = rank + 2
            rows.append(row)
        _write_trace(tmp_path, rank, rows)
    return manifest


def _write_trace(run, rank, rows):
    path = run / "trace" / f"dp_rank_{rank:05}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_audit_weighted_uses_ordinary_dp_and_rank_local_token_denominators(tmp_path):
    manifest = _run(tmp_path, "weighted")
    archived_manifest = manifest.rename(tmp_path / "archived.toml")
    report = audit_training_run(tmp_path, manifest=archived_manifest)
    assert report["ordinary_dp_size"] == 2
    assert report["rank_local_ce_available"]
    assert report["totals"]["scheduled_slots"] == 4
    assert report["totals"]["delivered_and_committed_questions"] == 8
    assert report["totals"]["observed_candidate_attempts"] == 9
    assert report["totals"]["skip_reasons"] == {"no_rows": 1}
    assert report["totals"]["action_scalars"] == 12
    assert report["totals"]["supervision_fraction"] == 20 / 40
    assert report["totals"]["local_ce_sum"] == 32
    assert report["totals"]["local_ce_tokens"] == 20
    assert report["max_reconstructed_step_ce_abs_error"] == 0
    assert all(source["answer_ce"] == 1.6 for source in report["per_source"].values()
               if source["delivered_and_committed_questions"])


def test_audit_coverage_exposes_each_rank_and_preserves_legacy_ce_availability(tmp_path):
    _run(tmp_path, "coverage")
    report = audit_training_run(tmp_path)
    assert report["source_by_slot"] == [0, 1]
    assert not report["rank_local_ce_available"]
    assert report["per_source"]["0"]["answer_ce"] is None
    assert report["coverage_matrix"][1]["global_id"] == 1
    assert [row["rank"] for row in report["coverage_matrix"][1]["ranks"]] == [0, 1]


@pytest.mark.parametrize("mode", ["weighted", "fixed"])
def test_audit_counts_packed_source_slots_and_padding_separately(tmp_path, mode):
    _run(tmp_path, "weighted")
    snapshot_path = tmp_path / "run_config.json"
    snapshot = json.loads(snapshot_path.read_text())
    snapshot["settings"]["sft"] = {
        "packing": True, "samples_per_pack": 2, "max_sequence_length": 6, "fixed_length_padding": True,
    }
    fixed_sources = [1, 0] if mode == "fixed" else []
    snapshot["settings"]["data"].update(mode=mode, fixed_sources=fixed_sources)
    snapshot_path.write_text(json.dumps(snapshot))
    schedule = SourceSchedule([4, 2], seed=42, mode=mode, fixed_sources=fixed_sources)
    for rank in range(2):
        trace_path = tmp_path / "trace" / f"dp_rank_{rank:05}.jsonl"
        rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
        for slot, record in enumerate(rows):
            samples = []
            for sample_id in (slot * 2, slot * 2 + 1):
                sample = dict(record, global_id=sample_id, source=schedule.source_at(sample_id),
                              key=hashlib.sha256(f"{rank}/{sample_id}".encode()).hexdigest())
                samples.append(sample)
            record.update(
                source=samples[0]["source"], samples=samples, num_questions=2, padding_tokens=2,
                physical_sequence_length=12, segment_lengths=[5, 5, 1, 1],
                grid=samples[0]["grid"] + samples[1]["grid"],
            )
            for field in ("supervised_tokens", "local_loss_sum", "local_loss_tokens", "sequence_length",
                          "vision_tokens", "state_dims", "action_rows", "action_scalars"):
                record[field] *= 2
        _write_trace(tmp_path, rank, rows)
    report = audit_training_run(tmp_path)
    assert report["totals"]["scheduled_slots"] == 8
    assert report["totals"]["scheduled_microbatches"] == 8
    assert report["totals"]["delivered_and_committed_questions"] == 16
    assert report["totals"]["nonpadding_tokens"] == 80
    assert report["totals"]["physical_tokens"] == 96
    assert report["totals"]["padding_tokens"] == 16
    assert report["max_reconstructed_step_ce_abs_error"] == 0
    assert all(source["answer_ce"] is None for source in report["per_source"].values())
    if mode == "fixed":
        assert report["source_by_slot"] == [1, 0] * 4

    rows[0].update(physical_sequence_length=11, padding_tokens=1, segment_lengths=[5, 5, 1])
    _write_trace(tmp_path, rank, rows)
    with pytest.raises(ValueError, match="configured fixed length"):
        audit_training_run(tmp_path)


def test_audit_replays_variable_sample_cursors_and_checks_maximal_packs(tmp_path):
    _run(tmp_path, "weighted")
    snapshot_path = tmp_path / "run_config.json"
    snapshot = json.loads(snapshot_path.read_text())
    snapshot["settings"]["sft"] = {
        "packing": True, "fixed_length_padding": True, "pack_token_budget": 12, "max_sequence_length": 8,
    }
    snapshot_path.write_text(json.dumps(snapshot))
    schedule = SourceSchedule([4, 2], seed=42, mode="weighted")
    for rank, packs in enumerate((((7, 5), (8,), (5, 7), (6, 6)), ((8,), (6, 6), (5, 6), (5,)))):
        trace_path = tmp_path / "trace" / f"dp_rank_{rank:05}.jsonl"
        rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
        cursor = 0
        for record, lengths in zip(rows, packs, strict=True):
            samples = []
            for length in lengths:
                samples.append(dict(record, global_id=cursor, source=schedule.source_at(cursor),
                                    key=hashlib.sha256(f"{rank}/{cursor}".encode()).hexdigest(),
                                    sequence_length=length))
                cursor += 1
            pad = 12 - sum(lengths)
            record.update(source=samples[0]["source"], samples=samples, num_questions=len(samples),
                          padding_tokens=pad, physical_sequence_length=12,
                          segment_lengths=[*lengths, *([pad] if pad else [])],
                          grid=[grid for sample in samples for grid in sample["grid"]])
            for field in ("sequence_length", "vision_tokens", "supervised_tokens", "state_dims", "action_rows",
                          "action_scalars", "local_loss_sum", "local_loss_tokens"):
                record[field] = sum(sample[field] for sample in samples)
        _write_trace(tmp_path, rank, rows)

    report = audit_training_run(tmp_path)
    assert report["pack_token_budget"] == 12
    assert report["sample_slots_per_rank"] == [7, 6]
    assert report["totals"]["delivered_and_committed_questions"] == 13
    assert report["totals"]["physical_tokens"] == 96

    sample = rows[1]["samples"][0]
    sample["sequence_length"] = 4
    rows[1].update(sequence_length=10, segment_lengths=[4, 6, 2], padding_tokens=2)
    _write_trace(tmp_path, rank, rows)
    with pytest.raises(ValueError, match="fits in the preceding token budget"):
        audit_training_run(tmp_path)


def test_audit_uses_aligned_occupancy_for_maximal_packing(tmp_path):
    _run(tmp_path, "weighted")
    snapshot_path = tmp_path / "run_config.json"
    snapshot = json.loads(snapshot_path.read_text())
    snapshot["settings"]["parallel"].update(tp=1, cp=2)
    snapshot["settings"]["data"]["pack_segment_alignment"] = 4
    snapshot["settings"]["sft"] = {
        "packing": True, "fixed_length_padding": True, "pack_token_budget": 12, "max_sequence_length": 8,
    }
    snapshot_path.write_text(json.dumps(snapshot))
    for rank in range(2):
        path = tmp_path / "trace" / f"dp_rank_{rank:05}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for record in rows:
            record.update(samples=[dict(record)], num_questions=1, padding_tokens=7,
                          physical_sequence_length=12, segment_lengths=[8, 4], logical_segment_lengths=[5, 4])
        _write_trace(tmp_path, rank, rows)

    result = audit_training_run(tmp_path)
    assert result["totals"]["delivered_and_committed_questions"] == 8
    assert result["totals"]["physical_tokens"] == 96
    assert result["totals"]["nonpadding_tokens"] == 40
    assert result["totals"]["padding_tokens"] == 56

    rows[1]["samples"][0]["sequence_length"] = 4
    rows[1].update(sequence_length=4, segment_lengths=[4, 8], logical_segment_lengths=[4, 8], padding_tokens=8)
    _write_trace(tmp_path, 1, rows)
    with pytest.raises(ValueError, match="fits in the preceding token budget"):
        audit_training_run(tmp_path)


@pytest.mark.parametrize("damage, error", [
    ("source", "source must be"),
    ("slot", "global_id must be"),
    ("key", "duplicate window key"),
    ("denominator", "local CE denominator"),
    ("step_loss", "inconsistent step loss"),
    ("partial_ce", "only part of the run"),
    ("missing_rank", "expected DP ranks"),
])
def test_audit_rejects_missing_or_mismatched_p8_evidence(tmp_path, damage, error):
    _run(tmp_path, "weighted")
    path = tmp_path / "trace" / "dp_rank_00001.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if damage == "missing_rank":
        path.unlink()
    else:
        if damage == "source":
            rows[0]["source"] = 1 - rows[0]["source"]
        elif damage == "slot":
            rows.insert(0, rows[0])
        elif damage == "key":
            rank0 = tmp_path / "trace" / "dp_rank_00000.jsonl"
            rows[0]["key"] = json.loads(rank0.read_text(encoding="utf-8").splitlines()[0])["key"]
        elif damage == "denominator":
            rows[0]["local_loss_tokens"] += 1
        elif damage == "step_loss":
            rows[0]["loss"] += 0.5
        elif damage == "partial_ce":
            del rows[0]["local_loss_tokens"], rows[0]["local_loss_sum"]
        _write_trace(tmp_path, 1, rows)
    with pytest.raises(ValueError, match=error):
        audit_training_run(tmp_path)
