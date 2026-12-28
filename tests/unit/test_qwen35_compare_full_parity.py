"""Whole-tensor comparisons are keyed by parameter and global shard interval."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[2] / "tools" / "compare_full_model_parity.py"
spec = importlib.util.spec_from_file_location("compare_full_model_parity", PATH)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def _snapshot(root, cuts, *, grad_delta=0, initial_delta=0):
    # A single globally shaped parameter with a BF16 high word and int16 low word.
    # Deliberately write rank-to-shard assignment and entry order differently.
    weights = np.arange(8, dtype=np.float32).reshape(4, 2) + 1
    initial = weights.copy(); initial[0, 0] += initial_delta
    grads = np.arange(8, dtype=np.float32).reshape(4, 2) / 8
    grads[1, 1] += grad_delta
    stages = {
        "initial-weights": [("parameter", "torch.bfloat16", initial)],
        "step-001-grad": [("parameter", "torch.float32", grads)],
        "step-001-weights": [("parameter", "torch.bfloat16", weights)],
        "step-001-optimizer": [
            ("parameter::exp_avg", "torch.float32", grads),
            ("parameter::exp_avg_sq", "torch.float32", grads * grads),
            ("parameter::master_param", "torch.int16", np.zeros((4, 2), dtype=np.int16)),
        ],
    }
    for rank, (start, end) in enumerate(cuts):
        directory = root / f"rank-{rank:05d}"
        directory.mkdir(parents=True)
        (directory / "complete.json").write_text(json.dumps({"version": 1, "rank": rank, "steps": 1}))
        for stage, values in stages.items():
            entries = []
            data = bytearray()
            for name, dtype, values_full in (reversed(values) if rank else values):
                chunk = values_full[start:end].copy()
                if dtype == "torch.bfloat16":
                    raw = (chunk.view(np.uint32) >> 16).astype("<u2").tobytes()
                elif dtype == "torch.float32":
                    raw = chunk.astype("<f4").tobytes()
                else:
                    raw = chunk.astype("<i2").tobytes()
                entries.append(dict(name=name, dtype=dtype, shape=list(chunk.shape), numel=chunk.size,
                                    offset=len(data), nbytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                                    global_shape=[4, 2], global_offset=[start, 0],
                                    placements=["S(0)"], mesh_ranks=[0, 1]))
                data.extend(raw)
            binary = stage + ".bin"
            (directory / binary).write_bytes(data)
            manifest = dict(version=1, rank=rank, step=0 if stage == "initial-weights" else 1,
                            stage=stage, binary=binary, entries=entries,
                            metadata={"groups": [1]} if stage.endswith("optimizer") else {})
            (directory / (stage + ".json")).write_text(json.dumps(manifest))


def test_reassembles_different_rank_ownership_and_compares_fp32_masters(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _snapshot(a, [(0, 2), (2, 4)])
    _snapshot(b, [(1, 4), (0, 1)])
    result = compare.compare(a, b, steps=1, atol=0, rtol=0, world_size=2)
    assert result["status"] == "PASS" and result["initial_weights_exact"]
    assert sum(x["compared_elements"] for x in result["tensors"]) == 6 * 8
    master = next(x for x in result["tensors"] if x["name"] == "parameter::master_param")
    assert master["reconstructed_fp32_master"] and master["violations"] == 0


def test_full_gradient_mismatch_and_corruption_are_not_hidden(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _snapshot(a, [(0, 2), (2, 4)])
    _snapshot(b, [(1, 4), (0, 1)], grad_delta=0.125)
    result = compare.compare(a, b, steps=1, atol=0, rtol=0, world_size=2)
    assert result["status"] == "MISMATCH"
    assert next(x for x in result["tensors"] if x["stage"] == "step-001-grad")["violations"] == 1
    binary = b / "rank-00000" / "step-001-grad.bin"
    data = bytearray(binary.read_bytes()); data[0] ^= 1; binary.write_bytes(data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare.compare(a, b, steps=1, atol=1, rtol=1, world_size=2)


def test_initial_weights_must_match_exactly_regardless_of_tolerance(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _snapshot(a, [(0, 2), (2, 4)])
    _snapshot(b, [(1, 4), (0, 1)], initial_delta=1.0)
    result = compare.compare(a, b, steps=1, atol=1000, rtol=1000, world_size=2)
    assert result["status"] == "MISMATCH" and not result["initial_weights_exact"]


def _trace(root, *, pixel_change=False, loss_change=0.0):
    directory = root / "trace"
    directory.mkdir(parents=True)
    for rank in range(2):
        rows = []
        for mb in range(3):
            row = dict(rank=rank, iteration=1, optimizer_step=1, global_id=rank * 3 + mb,
                       execution_rank=rank, execution_microbatch=mb, input_ids_hash="input",
                       labels_hash="labels", mask_hash="mask", pixels_hash="changed" if pixel_change else "pixels",
                       segment_lengths=[24576], grid=[[1, 2, 2]], sequence_length=24000,
                       physical_sequence_length=24576, padding_tokens=576, supervised_tokens=10, vision_tokens=4,
                       num_questions=1, samples=[{"key": "sample", "pixels_hash": "pixels"}], source=27,
                       key="sample", chunk=0, epoch=0, position=0, index=0, worker=0, skips=[], action_rows=1,
                       action_scalars=1, camera_valid=1, media_delta_s=0, requested_rows=1, state_dims=1,
                       local_loss_tokens=10, local_loss_sum=1.0 + loss_change, loss=0.1, grad_norm=2.0, lr=1e-5)
            rows.append(json.dumps(row))
        (directory / f"dp_rank_{rank:05d}.jsonl").write_text("\n".join(rows) + "\n")


def test_trace_requires_all_packs_images_routes_and_loss(tmp_path):
    a, b = tmp_path / "ra", tmp_path / "rb"
    _trace(a); _trace(b)
    result = compare.compare_traces(a, b, steps=1, atol=0, rtol=0, world_size=2)
    assert result["status"] == "PASS" and result["compared_packs"] == 6
    c = tmp_path / "rc"; _trace(c, loss_change=0.1)
    assert compare.compare_traces(a, c, steps=1, atol=0, rtol=0, world_size=2)["status"] == "MISMATCH"
    d = tmp_path / "rd"; _trace(d, pixel_change=True)
    with pytest.raises(ValueError, match="Input, sample or routing mismatch"):
        compare.compare_traces(a, d, steps=1, atol=1, rtol=1, world_size=2)


def test_run_config_rejects_any_unrelated_change(tmp_path):
    a, b = tmp_path / "cfg-a" / "run", tmp_path / "cfg-b" / "run"
    a.mkdir(parents=True); b.mkdir(parents=True)
    for run in (a, b):
        (run.parent / "exit").write_text("0\n")
        (run.parent / "integrity.json").write_text(json.dumps({"status": "PASS"}))
    base = dict(backend="torch_fsdp2", code_sha256="source", megatron_revision="fixed",
                packages={"torch": "fixed"}, world_size=8, gradient_accumulation=3,
                settings={"train": {"global_batch_size": 24, "micro_batch_size": 1}, "sft": {"pack_token_budget": 24576}})
    candidate = json.loads(json.dumps(base))
    candidate["settings"]["train"].update(diagnostic_mixed_gdn_core_ffn=True,
                                          gdn_core_recompute_positions=[0, 2])
    (a / "run_config.json").write_text(json.dumps(base))
    (b / "run_config.json").write_text(json.dumps(candidate))
    assert compare.compare_run_configs(a, b, comparison="mixed")["status"] == "PASS"
    with pytest.raises(ValueError, match="Repeated baseline settings differ"):
        compare.compare_run_configs(a, b, comparison="repeat")
    candidate["settings"]["train"]["global_batch_size"] = 32
    (b / "run_config.json").write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="other than the allowed replay knobs"):
        compare.compare_run_configs(a, b, comparison="mixed")


def test_omission_from_both_snapshots_still_fails_coverage(tmp_path):
    roots = [tmp_path / "a", tmp_path / "b"]
    for root in roots:
        _snapshot(root, [(0, 2), (2, 4)])
        for rank in range(2):
            directory = root / f"rank-{rank:05d}"
            path = directory / "step-001-optimizer.json"
            manifest = json.loads(path.read_text())
            old = (directory / manifest["binary"]).read_bytes()
            kept = [entry for entry in manifest["entries"] if not entry["name"].endswith("::exp_avg")]
            data = bytearray()
            for entry in kept:
                chunk = old[entry["offset"]:entry["offset"] + entry["nbytes"]]
                entry["offset"] = len(data)
                data.extend(chunk)
            manifest["entries"] = kept
            (directory / manifest["binary"]).write_bytes(data)
            path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="optimizer state coverage"):
        compare.compare(*roots, steps=1, atol=0, rtol=0, world_size=2)


def test_master_reconstruction_handles_negative_remainder_and_bf16_sign():
    highs = np.array([0x3f81, 0x3f80, 0xbf81, 0xbf80], dtype=np.uint16)
    lows = np.array([-1, 0, -32768, 32767], dtype=np.int16)
    expected = np.array([0x3f80ffff, 0x3f800000, 0xbf808000, 0xbf807fff], dtype=np.uint32)
    got = compare._master(highs, lows).astype(np.float32).view(np.uint32)
    np.testing.assert_array_equal(got, expected)
