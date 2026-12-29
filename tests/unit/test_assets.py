import pytest

from qwen_sft.assets import compare_export, inspect_weights


def test_roundtrip_compares_values_and_detects_truncated_shard(tmp_path):
    np = pytest.importorskip("numpy")
    save_file = pytest.importorskip("safetensors.numpy").save_file
    original, exported = tmp_path / "original", tmp_path / "exported"
    original.mkdir()
    exported.mkdir()
    weights = {"model.weight": np.arange(24, dtype=np.float32).reshape(2, 12)}
    save_file({**weights, "mtp.weight": np.zeros(1, dtype=np.float32)}, original / "model.safetensors")
    output = exported / "model.safetensors"
    save_file(weights, output)
    report = compare_export(original, exported, buffer_size=16)
    assert report["status"] == "PASS"
    assert report["skipped_mtp"] == ["mtp.weight"]

    missing_mtp = compare_export(original, exported, buffer_size=16, include_mtp=True)
    assert missing_mtp["status"] == "FAIL"
    assert missing_mtp["missing"] == ["mtp.weight"]
    save_file({**weights, "mtp.weight": np.ones(1, dtype=np.float32)}, output)
    changed_mtp = compare_export(original, exported, buffer_size=16, include_mtp=True)
    assert changed_mtp["status"] == "FAIL"
    assert "mtp.weight" in changed_mtp["differences"]

    weights["model.weight"][1, -1] = 10
    save_file(weights, output)
    report = compare_export(original, exported, buffer_size=16)
    assert report["status"] == "FAIL"
    assert report["differences"] == {"model.weight": "content_diff_in_block_at_80"}

    output.write_bytes(output.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Shard byte count"):
        inspect_weights(exported)
