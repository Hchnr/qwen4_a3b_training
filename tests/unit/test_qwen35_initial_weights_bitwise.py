"""The diagnostic initial-state claim is about bits, not numeric equality."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "initial_bitwise", ROOT / "tools" / "compare_initial_weights_bitwise.py"
)
bitwise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bitwise)
fixture_spec = importlib.util.spec_from_file_location(
    "full_parity_fixture", ROOT / "tests" / "unit" / "test_qwen35_compare_full_parity.py"
)
fixture = importlib.util.module_from_spec(fixture_spec)
fixture_spec.loader.exec_module(fixture)


def _set_first_bf16(root, bits):
    """Change global element zero and keep the snapshot's own digest valid."""
    for rank in range(2):
        directory = root / f"rank-{rank:05d}"
        manifest_file = directory / "initial-weights.json"
        manifest = json.loads(manifest_file.read_text())
        entry, = manifest["entries"]
        if entry["global_offset"][0] != 0 or not entry["numel"]:
            continue
        binary = directory / manifest["binary"]
        data = bytearray(binary.read_bytes())
        offset = entry["offset"]
        data[offset:offset + 2] = np.array([bits], dtype="<u2").tobytes()
        binary.write_bytes(data)
        entry["sha256"] = hashlib.sha256(data[offset:offset + entry["nbytes"]]).hexdigest()
        manifest_file.write_text(json.dumps(manifest))
        return
    raise AssertionError("test fixture did not contain global element zero")


def _add_second_initial_parameter(root, *, reverse):
    for rank in range(2):
        directory = root / f"rank-{rank:05d}"
        path = directory / "initial-weights.json"
        manifest = json.loads(path.read_text())
        binary = directory / manifest["binary"]
        data = binary.read_bytes()
        old, = manifest["entries"]
        second = dict(old, name="another_parameter")
        entries = [old, second]
        if reverse:
            entries.reverse()
        payload = bytearray()
        for entry in entries:
            entry["offset"] = len(payload)
            payload.extend(data)
        manifest["entries"] = entries
        binary.write_bytes(payload)
        path.write_text(json.dumps(manifest))


def test_bitwise_equal_with_different_rank_shards_and_parameter_order(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture._snapshot(a, [(0, 2), (2, 4)])
    fixture._snapshot(b, [(1, 4), (0, 1)])
    _add_second_initial_parameter(a, reverse=False)
    _add_second_initial_parameter(b, reverse=True)
    result = bitwise.compare_initial(a, b, steps=1, world_size=2,
                                     expected_tensors=2, expected_elements=16)
    assert result["status"] == "PASS"
    assert result["compared_tensors"] == 2
    assert result["compared_elements"] == 16
    assert result["compared_bytes_per_run"] == 32
    assert all(t["different_bytes"] == 0 and t["nonfinite_values"] == 0 for t in result["tensors"])
    with pytest.raises(ValueError, match="parameter count"):
        bitwise.compare_initial(a, b, steps=1, world_size=2, expected_tensors=3)
    with pytest.raises(ValueError, match="element count"):
        bitwise.compare_initial(a, b, steps=1, world_size=2, expected_elements=17)


def test_signed_zero_is_not_silently_treated_as_bitwise_equal(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture._snapshot(a, [(0, 2), (2, 4)])
    fixture._snapshot(b, [(1, 4), (0, 1)])
    _set_first_bf16(a, 0x0000)
    _set_first_bf16(b, 0x8000)
    # The old numeric comparator returned 0 violations here. Each file's own
    # SHA is still valid, so this specifically tests cross-run raw bytes.
    result = bitwise.compare_initial(a, b, steps=1, world_size=2)
    assert result["status"] == "MISMATCH"
    tensor, = result["tensors"]
    assert tensor["different_elements"] == 1 and tensor["different_bytes"] == 1
    assert tensor["first_different_global_element"] == 0


def test_float32_signed_zero_is_checked_as_raw_bytes(tmp_path):
    a, b = tmp_path / "positive.bin", tmp_path / "negative.bin"
    a.write_bytes(np.array([0x00000000], dtype="<u4").tobytes())
    b.write_bytes(np.array([0x80000000], dtype="<u4").tobytes())
    def piece(path):
        return [dict(entry=dict(global_shape=[1], dtype="torch.float32", offset=0),
                     path=path, start=0, end=1)]
    result = bitwise._compare_bits("float32_weight", piece(a), piece(b))
    assert result["different_elements"] == 1 and result["different_bytes"] == 1
    assert result["first_different_global_element"] == 0


def test_identical_nonfinite_initial_values_are_rejected(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture._snapshot(a, [(0, 2), (2, 4)])
    fixture._snapshot(b, [(1, 4), (0, 1)])
    _set_first_bf16(a, 0x7FC1)
    _set_first_bf16(b, 0x7FC1)
    result = bitwise.compare_initial(a, b, steps=1, world_size=2)
    assert result["status"] == "MISMATCH"
    assert result["tensors"][0]["different_bytes"] == 0
    assert result["tensors"][0]["nonfinite_values"] == 2


def test_corruption_missing_rank_and_invalid_coverage_fail_closed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture._snapshot(a, [(0, 2), (2, 4)])
    fixture._snapshot(b, [(1, 4), (0, 1)])
    binary = b / "rank-00000" / "initial-weights.bin"
    data = bytearray(binary.read_bytes())
    data[0] ^= 1
    binary.write_bytes(data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        bitwise.compare_initial(a, b, steps=1, world_size=2)

    c = tmp_path / "c"
    fixture._snapshot(c, [(1, 4), (0, 1)])
    (c / "rank-00001" / "complete.json").unlink()
    with pytest.raises(FileNotFoundError):
        bitwise.compare_initial(a, c, steps=1, world_size=2)

    d = tmp_path / "d"
    fixture._snapshot(d, [(0, 2), (2, 4)])
    manifest = d / "rank-00001" / "initial-weights.json"
    value = json.loads(manifest.read_text())
    value["entries"][0]["global_offset"][0] = 1
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Missing or overlapping"):
        bitwise.compare_initial(a, d, steps=1, world_size=2)


def test_names_dtype_and_rank_set_must_match(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture._snapshot(a, [(0, 2), (2, 4)])
    fixture._snapshot(b, [(1, 4), (0, 1)])
    _add_second_initial_parameter(a, reverse=False)
    with pytest.raises(ValueError, match="names or metadata differ"):
        bitwise.compare_initial(a, b, steps=1, world_size=2)

    c = tmp_path / "c"
    fixture._snapshot(c, [(0, 2), (2, 4)])
    for rank in range(2):
        path = c / f"rank-{rank:05d}" / "initial-weights.json"
        manifest = json.loads(path.read_text())
        # Both are two-byte types, so file length and SHA remain valid.
        manifest["entries"][0]["dtype"] = "torch.int16"
        path.write_text(json.dumps(manifest))
    original = tmp_path / "original"
    fixture._snapshot(original, [(0, 2), (2, 4)])
    with pytest.raises(ValueError, match="shape or dtype differs"):
        bitwise.compare_initial(original, c, steps=1, world_size=2)
    (c / "rank-00002").mkdir()
    with pytest.raises(ValueError, match="rank set differs"):
        bitwise.compare_initial(original, c, steps=1, world_size=2)


def _snapshot_eight_rank_attempt(attempt):
    run = attempt / "run"
    run.mkdir(parents=True)
    (attempt / "exit").write_text("0\n")
    (attempt / "integrity.json").write_text(json.dumps({"status": "PASS"}))
    config = dict(backend="torch_fsdp2", code_sha256="fixed", megatron_revision="fixed",
                  packages={"torch": "fixed"}, world_size=8, gradient_accumulation=3,
                  settings={"train": {"global_batch_size": 24, "micro_batch_size": 1}, "sft": {"pack_token_budget": 24576}})
    (run / "run_config.json").write_text(json.dumps(config))
    for rank in range(8):
        directory = attempt / "parity" / f"rank-{rank:05d}"
        directory.mkdir(parents=True)
        raw = np.array([0 if rank == 2 else 0x3F80], dtype="<u2").tobytes()
        (directory / "initial-weights.bin").write_bytes(raw)
        entry = dict(name="weight", dtype="torch.bfloat16", shape=[1], numel=1, offset=0,
                     nbytes=2, sha256=hashlib.sha256(raw).hexdigest(), global_shape=[8],
                     global_offset=[rank], placements=["S(0)"], mesh_ranks=list(range(8)))
        manifest = dict(version=1, rank=rank, step=0, stage="initial-weights", binary="initial-weights.bin",
                        entries=[entry], metadata={})
        (directory / "initial-weights.json").write_text(json.dumps(manifest))
        (directory / "complete.json").write_text(json.dumps({"version": 1, "rank": rank, "steps": 1}))
    return run


def test_cli_checks_provenance_counts_and_never_overwrites(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run_a, run_b = _snapshot_eight_rank_attempt(a), _snapshot_eight_rank_attempt(b)
    output = tmp_path / "result.json"
    command = [sys.executable, str(ROOT / "tools" / "compare_initial_weights_bitwise.py"),
               str(a / "parity"), str(b / "parity"), "--reference-run", str(run_a),
               "--candidate-run", str(run_b), "--steps", "1", "--comparison", "repeat",
               "--expected-tensors", "1", "--expected-elements", "8", "--out", str(output)]
    first = subprocess.run(command, text=True, capture_output=True, check=False)
    assert first.returncode == 0, first.stderr
    result = json.loads(output.read_text())
    assert result["status"] == "PASS" and result["compared_bytes_per_run"] == 16
    before = output.read_bytes()
    second = subprocess.run(command, text=True, capture_output=True, check=False)
    assert second.returncode != 0 and "FileExistsError" in second.stderr
    assert output.read_bytes() == before

    changed = json.loads((run_b / "run_config.json").read_text())
    changed["settings"]["train"]["global_batch_size"] = 32
    (run_b / "run_config.json").write_text(json.dumps(changed))
    command[-1] = str(tmp_path / "mismatch.json")
    mismatch = subprocess.run(command, text=True, capture_output=True, check=False)
    assert mismatch.returncode != 0 and "settings differ" in mismatch.stderr
    assert not Path(command[-1]).exists()

    changed["settings"]["train"]["global_batch_size"] = 24
    (run_b / "run_config.json").write_text(json.dumps(changed))
    directory = b / "parity" / "rank-00002"
    data = np.array([0x8000], dtype="<u2").tobytes()
    (directory / "initial-weights.bin").write_bytes(data)
    manifest_file = directory / "initial-weights.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["entries"][0]["sha256"] = hashlib.sha256(data).hexdigest()
    manifest_file.write_text(json.dumps(manifest))
    command[-1] = str(tmp_path / "signed-zero.json")
    mismatch = subprocess.run(command, text=True, capture_output=True, check=False)
    assert mismatch.returncode == 1
    result = json.loads(Path(command[-1]).read_text())
    assert result["status"] == "MISMATCH" and result["tensors"][0]["different_bytes"] == 1
