import json
import subprocess
import sys
from pathlib import Path

import pytest

from qwen4_train.checkpoint import load_completion, prepare_resume_checkpoint, publish_completion, truncate_trace


def artifacts(run, iteration):
    name = f"iter_{iteration:07d}"
    model = run / "checkpoints" / name
    model.mkdir(parents=True)
    (model / "metadata.json").write_text('{"format":"torch_dist"}', encoding="utf-8")
    (model / "__0_0.distcp").write_bytes(b"checkpoint")
    loader = run / "dataloader" / name / "mp_rank_00"
    loader.mkdir(parents=True)
    files = {rank: loader / f"train_dataloader_dprank{rank:03d}.pt" for rank in (0, 1)}
    for rank, path in files.items():
        path.write_bytes(f"state{rank}".encode())
    return model, files


def test_completion_uses_previous_complete_checkpoint_when_new_write_is_partial(tmp_path):
    model, files = artifacts(tmp_path, 20)
    expected = publish_completion(tmp_path, 20, model_directory=model, rank_states=files, dp_size=2)
    new_model, new_files = artifacts(tmp_path, 30)
    (new_model.parent / "latest_checkpointed_iteration.txt").write_text("30\n", encoding="utf-8")
    with pytest.raises(ValueError, match="every expected DP rank"):
        publish_completion(tmp_path, 30, model_directory=new_model, rank_states={0: new_files[0]}, dp_size=2)
    assert load_completion(tmp_path, expected_dp_size=2) == expected
    with pytest.raises(ValueError, match="no completion marker"):
        load_completion(tmp_path, 30)
    with pytest.raises(ValueError, match="current topology"):
        load_completion(tmp_path, expected_dp_size=8)


def test_completion_rejects_mixed_iteration_or_modified_artifact(tmp_path):
    model, files = artifacts(tmp_path, 20)
    _, wrong_files = artifacts(tmp_path, 21)
    with pytest.raises(ValueError, match="belongs|belong"):
        publish_completion(tmp_path, 20, model_directory=model, rank_states=wrong_files, dp_size=2)
    publish_completion(tmp_path, 20, model_directory=model, rank_states=files, dp_size=2)
    # Same-length edits are detected for rank state and small metadata.
    files[1].write_bytes(b"state0")
    with pytest.raises(ValueError, match="loader state for DP rank 1 differs"):
        load_completion(tmp_path)
    files[1].write_bytes(b"state1")
    (model / "metadata.json").unlink()
    with pytest.raises(ValueError, match="native model artifacts differ"):
        load_completion(tmp_path)


def test_resume_view_uses_immutable_native_state_when_latest_is_torn(tmp_path):
    model, files = artifacts(tmp_path, 20)
    (model / "train_state.pt").write_bytes(b"complete state")
    (model / "run_config.yaml").write_text("saved: config\n")
    completion = publish_completion(tmp_path, 20, model_directory=model, rank_states=files, dp_size=2)
    torn_tracker = model.parent / "latest_train_state.pt"
    torn_tracker.write_bytes(b"partial write at later step")
    (model.parent / "latest_checkpointed_iteration.txt").write_text("30")

    view = prepare_resume_checkpoint(tmp_path, load_completion(tmp_path))
    (view / ".partial-tracker").write_bytes(b"temporary write from another rank")
    assert view == prepare_resume_checkpoint(tmp_path, completion)
    assert (view / "latest_train_state.pt").resolve() == model / "train_state.pt"
    assert (view / "latest_checkpointed_iteration.txt").read_text() == "20\n"
    assert (view / model.name / "run_config.yaml").read_text() == "saved: config\n"
    assert torn_tracker.read_bytes() == b"partial write at later step"
    assert load_completion(tmp_path) == completion


def test_resume_view_falls_back_to_text_and_rejects_unexpected_links(tmp_path):
    model, files = artifacts(tmp_path, 20)
    completion = publish_completion(tmp_path, 20, model_directory=model, rank_states=files, dp_size=2)
    view = prepare_resume_checkpoint(tmp_path, completion)
    assert not (view / "latest_train_state.pt").exists()
    assert (view / model.name).resolve() == model
    assert (view / "latest_checkpointed_iteration.txt").read_text() == "20\n"

    (view / model.name).unlink()
    other, _ = artifacts(tmp_path, 30)
    (view / model.name).symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="unexpected checkpoint resume view entry"):
        prepare_resume_checkpoint(tmp_path, completion)


def test_trace_truncation_drops_uncommitted_and_torn_records(tmp_path):
    path = tmp_path / "trace.jsonl"
    original = (
        b'{"iteration":1,"global_id":0}\n'
        b'{"iteration":1,"global_id":1}\n'
        b'{"iteration":2,"global_id":2}\n'
        b'{"iteration":2,"global_id":'
    )
    path.write_bytes(original)
    with pytest.raises(ValueError, match="committed boundary"):
        truncate_trace(path, 2, expected_slots=4)
    assert path.read_bytes() == original
    truncate_trace(path, 1, expected_slots=2)
    assert path.read_bytes().splitlines() == original.splitlines()[:2]


def trace(run, *, different=False, diagnostics=False, diagnostic_differences=False):
    for rank in range(2):
        path = run / "trace" / f"dp_rank_{rank:05d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for slot in range(6):
                record = {
                    "rank": rank, "global_id": slot, "iteration": slot // 3 + 1, "source": slot,
                    "key": f"synthetic-{rank}-{slot}", "epoch": 0, "position": slot, "worker": 0, "index": slot,
                    "chunk": 2, "input_ids_hash": "ids", "labels_hash": "labels", "mask_hash": "mask",
                    "grid": [1, 8, 8], "pixels_hash": "pixels", "lr": 1e-5, "optimizer_step": slot // 3 + 1,
                    "supervised_tokens": 19, "loss": 0.95, "skips": [],
                }
                if different and slot == 5 and rank == 1:
                    record["grid"] = [1, 8, 10]
                if diagnostics:
                    changed = diagnostic_differences and rank == 1 and slot >= 3
                    record.update(
                        local_loss_sum=20.0 if changed and slot == 5 else 19.0,
                        local_loss_tokens=19,
                        parameter_probes={"attention": {
                            "name": "attention.weight", "sampled_values": 4, "sample_sha256": ("b" if changed else "a") * 64,
                        }},
                    )
                stream.write(json.dumps(record) + "\n")


def test_compare_runs_cli(tmp_path):
    baseline = tmp_path / "baseline"
    resumed = tmp_path / "resumed"
    output = tmp_path / "compare"
    trace(baseline)
    trace(resumed)
    command = [
        sys.executable, str(Path(__file__).resolve().parents[2] / "tools" / "compare_runs.py"),
        "--baseline", str(baseline), "--resumed", str(resumed), "--from-step", "2", "--to-step", "2",
        "--out", str(output), "--expected-dp-size", "2",
    ]
    subprocess.run(command, check=True, capture_output=True)
    report = json.loads((output / "resume_check.json").read_text())
    assert report["status"] == "PASS" and report["compared_records"] == 6
    assert report["diagnostics"]["local_ce"]["compared_records"] == 0
    assert report["diagnostics"]["sampled_parameter_hashes"]["compared_probes"] == 0
    trace(resumed, different=True)
    result = subprocess.run(command, capture_output=True)
    assert result.returncode == 1
    report = json.loads((output / "resume_check.json").read_text())
    assert [item["field"] for item in report["differences"]] == ["grid"]

    snapshot = {"settings": {"parallel": {"tp": 1, "pp": 1, "cp": 1}}, "world_size": 2, "gradient_accumulation": 3}
    for run in (baseline, resumed):
        (run / "run_config.json").write_text(json.dumps(snapshot), encoding="utf-8")
        (run / "trace" / "dp_rank_00001.jsonl").unlink()
    result = subprocess.run(command[:-2], capture_output=True)
    assert result.returncode == 1
    report = json.loads((output / "resume_check.json").read_text())
    assert "missing DP rank traces" in report["error"]


def test_compare_runs_reports_local_ce_and_one_sample_hash_per_update(tmp_path):
    baseline, resumed, output = (tmp_path / name for name in ("baseline", "resumed", "compare"))
    trace(baseline, diagnostics=True)
    trace(resumed, diagnostics=True, diagnostic_differences=True)
    command = [
        sys.executable, str(Path(__file__).resolve().parents[2] / "tools" / "compare_runs.py"),
        "--baseline", str(baseline), "--resumed", str(resumed), "--from-step", "2", "--to-step", "2",
        "--out", str(output),
    ]

    subprocess.run(command, check=True, capture_output=True)
    report = json.loads((output / "resume_check.json").read_text())
    assert report["status"] == "PASS" and not report["differences"]
    local = report["diagnostics"]["local_ce"]
    assert local["compared_records"] == 6 and local["out_of_tolerance_count"] == 1
    assert local["max_abs_error"] == pytest.approx(1 / 19)
    assert local["out_of_tolerance"][0]["global_id"] == 5
    hashes = report["diagnostics"]["sampled_parameter_hashes"]
    assert hashes["compared_probes"] == 2 and hashes["mismatched_probes"] == 1
    assert hashes["by_group"]["attention"] == {"compared": 2, "matched": 1}
    assert hashes["mismatches"][0]["rank"] == 1 and hashes["mismatches"][0]["iteration"] == 2

    trace(baseline)
    subprocess.run(command, check=True, capture_output=True)
    report = json.loads((output / "resume_check.json").read_text())
    for diagnostic in report["diagnostics"].values():
        assert not diagnostic["baseline_available"] and diagnostic["resumed_available"]

    path = resumed / "trace" / "dp_rank_00001.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["local_loss_tokens"] = 18
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = subprocess.run(command, capture_output=True)
    assert result.returncode == 1
    assert "invalid rank-local loss" in json.loads((output / "resume_check.json").read_text())["error"]

    rows[-1]["local_loss_tokens"] = 19
    rows[-1]["parameter_probes"]["attention"]["sample_sha256"] = "a" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = subprocess.run(command, capture_output=True)
    assert result.returncode == 1
    assert "inconsistent parameter sample hashes" in json.loads((output / "resume_check.json").read_text())["error"]
