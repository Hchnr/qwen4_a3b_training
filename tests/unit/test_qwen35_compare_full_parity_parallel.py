"""Parallel results must retain the complete serial audit and add bit checks."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compare_full_model_parity as serial
import compare_full_model_parity_parallel as parallel


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / "unit" / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = _load("parity_fixture", "test_qwen35_compare_full_parity.py")
bitfixture = _load("bitwise_fixture", "test_qwen35_initial_weights_bitwise.py")


def _both(tmp_path, *, delta=0, same_shards=False):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture._snapshot(a, [(0, 2), (2, 4)])
    fixture._snapshot(b, [(0, 2), (2, 4)] if same_shards else [(1, 4), (0, 1)], grad_delta=delta)
    return a, b


def _compare(a, b, **kwargs):
    return parallel.compare_parallel(a, b, steps=1, atol=0, rtol=0, world_size=2, workers=2,
                                     expected_tensors=1, expected_elements=8, **kwargs)


@pytest.mark.parametrize("same_shards", [True, False])
def test_identical_serial_results_for_full_comparison(tmp_path, same_shards):
    a, b = _both(tmp_path, same_shards=same_shards)
    reference = serial.compare(a, b, steps=1, atol=0, rtol=0, world_size=2)
    result = _compare(a, b)
    assert result["status"] == reference["status"] == "PASS"
    assert result["tensors"] == reference["tensors"]
    assert result["initial_weights_exact"] and result["initial_elements"] == 8
    assert all(not x["different_bytes"] for x in result["initial_bitwise"])


def test_numerical_differences_match_serial_including_fp32_master(tmp_path):
    a, b = _both(tmp_path, delta=0.125)
    directory = b / "rank-00001"
    manifest_path = directory / "step-001-optimizer.json"
    manifest = json.loads(manifest_path.read_text())
    entry = next(x for x in manifest["entries"] if x["name"] == "parameter::master_param")
    binary = directory / manifest["binary"]
    data = bytearray(binary.read_bytes())
    data[entry["offset"]:entry["offset"] + 2] = np.array([-1], dtype="<i2").tobytes()
    binary.write_bytes(data)
    entry["sha256"] = hashlib.sha256(data[entry["offset"]:entry["offset"] + entry["nbytes"]]).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    reference = serial.compare(a, b, steps=1, atol=0, rtol=0, world_size=2)
    result = _compare(a, b)
    assert result["status"] == reference["status"] == "MISMATCH"
    assert result["tensors"] == reference["tensors"]
    grad = next(x for x in result["tensors"] if x["stage"] == "step-001-grad")
    master = next(x for x in result["tensors"] if x["name"] == "parameter::master_param")
    assert grad["violations"] == 1
    assert master["reconstructed_fp32_master"] and master["violations"] == 1


def test_rejects_signed_zero_that_serial_numeric_audit_misses(tmp_path):
    a, b = _both(tmp_path)
    bitfixture._set_first_bf16(a, 0x0000)
    bitfixture._set_first_bf16(b, 0x8000)
    reference = serial.compare(a, b, steps=1, atol=0, rtol=0, world_size=2)
    result = _compare(a, b)
    assert reference["status"] == "PASS"
    assert result["tensors"] == reference["tensors"]
    assert result["status"] == "MISMATCH" and not result["initial_weights_exact"]
    assert result["initial_bitwise"][0]["first_different_global_element"] == 0


def test_hash_corruption_rank_missing_and_coverage_overlap_fail(tmp_path):
    a, b = _both(tmp_path)
    binary = b / "rank-00000" / "step-001-grad.bin"
    original = binary.read_bytes()
    binary.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="checksum mismatch"):
        _compare(a, b)
    binary.write_bytes(original)
    shutil.rmtree(b / "rank-00001")
    with pytest.raises(ValueError, match="rank set differs"):
        _compare(a, b)
    shutil.rmtree(b)
    fixture._snapshot(b, [(0, 2), (2, 4)])
    path = b / "rank-00001" / "step-001-grad.json"
    manifest = json.loads(path.read_text())
    manifest["entries"][0]["global_offset"][0] = 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Missing or overlapping"):
        _compare(a, b)


def test_omitting_optimizer_state_from_both_is_rejected(tmp_path):
    a, b = _both(tmp_path)
    for root in (a, b):
        for rank in range(2):
            directory = root / f"rank-{rank:05d}"
            path = directory / "step-001-optimizer.json"
            manifest = json.loads(path.read_text())
            binary = directory / manifest["binary"]
            old = binary.read_bytes()
            kept = [x for x in manifest["entries"] if not x["name"].endswith("::exp_avg")]
            data = bytearray()
            for entry in kept:
                chunk = old[entry["offset"]:entry["offset"] + entry["nbytes"]]
                entry["offset"] = len(data)
                data.extend(chunk)
            manifest["entries"] = kept
            binary.write_bytes(data)
            path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="optimizer state coverage"):
        _compare(a, b)


def test_identity_changes_and_invalid_worker_limits_fail_closed(tmp_path, monkeypatch):
    a, b = _both(tmp_path)
    for count in (0, 8):
        with pytest.raises(ValueError, match="1–7 workers"):
            parallel.compare_parallel(a, b, steps=1, atol=0, rtol=0, world_size=2, workers=count)
    real = parallel._snapshot_identities
    calls = 0
    def changed(*args):
        nonlocal calls
        result = real(*args)
        calls += 1
        if calls == 2:
            result["modified"] = (1,)
        return result
    monkeypatch.setattr(parallel, "_snapshot_identities", changed)
    with pytest.raises(ValueError, match="changed during file verification"):
        _compare(a, b)


def _complete_eight_rank_attempt(attempt):
    run = bitfixture._snapshot_eight_rank_attempt(attempt)
    for rank in range(8):
        directory = attempt / "parity" / f"rank-{rank:05d}"
        for stage, entries in (
            ("step-001-grad", [("weight", "torch.float32", np.array([rank], dtype="<f4").tobytes())]),
            ("step-001-weights", [("weight", "torch.bfloat16", np.array([0 if rank == 2 else 0x3f80], dtype="<u2").tobytes())]),
            ("step-001-optimizer", [("weight::exp_avg", "torch.float32", np.array([rank], dtype="<f4").tobytes()),
                                    ("weight::exp_avg_sq", "torch.float32", np.array([rank * rank], dtype="<f4").tobytes()),
                                    ("weight::master_param", "torch.int16", np.array([0], dtype="<i2").tobytes())]),
        ):
            data, manifest_entries = bytearray(), []
            for name, dtype, raw in entries:
                manifest_entries.append(dict(name=name, dtype=dtype, shape=[1], numel=1, offset=len(data),
                    nbytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), global_shape=[8],
                    global_offset=[rank], placements=["S(0)"], mesh_ranks=list(range(8))))
                data.extend(raw)
            (directory / f"{stage}.bin").write_bytes(data)
            manifest = dict(version=1, rank=rank, step=1, stage=stage, binary=f"{stage}.bin",
                            entries=manifest_entries, metadata={"groups": [1]} if stage.endswith("optimizer") else {})
            (directory / f"{stage}.json").write_text(json.dumps(manifest))
    fixture._trace(run)
    for rank in range(2, 8):
        rows = [json.loads(x) for x in (run / "trace" / "dp_rank_00000.jsonl").read_text().splitlines()]
        for mb, row in enumerate(rows):
            row.update(rank=rank, global_id=rank * 3 + mb, execution_rank=rank)
        (run / "trace" / f"dp_rank_{rank:05d}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    return run


def test_eight_rank_cli_checks_provenance_trace_and_will_not_overwrite(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run_a, run_b = _complete_eight_rank_attempt(a), _complete_eight_rank_attempt(b)
    out = tmp_path / "full-parity.json"
    cmd = [sys.executable, str(ROOT / "tools" / "compare_full_model_parity_parallel.py"),
           str(a / "parity"), str(b / "parity"), "--reference-run", str(run_a),
           "--candidate-run", str(run_b), "--steps", "1", "--atol", "0", "--rtol", "0",
           "--loss-atol", "0", "--loss-rtol", "0", "--comparison", "repeat", "--workers", "2",
           "--expected-tensors", "1", "--expected-elements", "8", "--out", str(out)]
    first = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    result = json.loads(out.read_text())
    assert result["status"] == "PASS" and result["traces"]["compared_packs"] == 24
    assert result["run_configs"]["status"] == "PASS" and len(result["tensors"]) == 6
    before = out.read_bytes()
    again = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert again.returncode != 0 and "FileExistsError" in again.stderr
    assert out.read_bytes() == before
