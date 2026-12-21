import hashlib
import json

import pytest

from tools.compare_performance import _compare_inputs, _run_result


def _benchmark(run, *, ep, step_ms, backend="megatron", change_sample=False):
    trace = run / "trace"
    trace.mkdir(parents=True)
    snapshot = {
        "world_size": 2, "gradient_accumulation": 2,
        "code_sha256": "same-code", "megatron_revision": "pinned" if backend == "megatron" else None,
        "settings": {
            "data": {"mode": "weighted", "seed": 42}, "model": {"hf_revision": "pinned"}, "sft": {},
            "parallel": {"tp": 1, "pp": 1, "cp": 1, "ep": ep, "etp": 1},
            "train": {"train_iters": 3, "global_batch_size": 4, "micro_batch_size": 1},
        },
    }
    if backend != "megatron":
        snapshot["backend"] = backend
    (run / "run_config.json").write_text(json.dumps(snapshot), encoding="utf-8")
    for rank in range(2):
        with (trace / f"dp_rank_{rank:05}.jsonl").open("w", encoding="utf-8") as output:
            for slot in range(6):
                iteration = slot // 2 + 1
                digest = hashlib.sha256(f"{rank}/{slot}".encode()).hexdigest()
                row = {
                    "iteration": iteration, "optimizer_step": iteration, "rank": rank, "global_id": slot,
                    "key": digest, "source": 0, "epoch": 0, "position": slot, "index": slot, "worker": rank,
                    "chunk": 0, "grid": [[1, 1, 1]], "sequence_length": 5 + rank, "supervised_tokens": 2 + rank,
                    "vision_tokens": 1, "input_ids_hash": digest, "labels_hash": digest, "mask_hash": digest,
                    "pixels_hash": "a" * 64 if change_sample and rank == 1 and slot == 4 else digest,
                    "cuda_peak_allocated": (rank + 1) * 1024**3, "cuda_peak_reserved": (rank + 2) * 1024**3,
                }
                output.write(json.dumps(row) + "\n")
    log = run / "native.log"
    with log.open("w", encoding="utf-8") as output:
        output.write("[before the start of training step] datetime: 2026-01-01 00:00:00.000000\n")
        for step, ms in enumerate(step_ms, 1):
            output.write(f" [2026-01-01 00:00:{step:02}.000000] iteration {step}/ 3 | consumed samples: {step * 4} | "
                         f"elapsed time per iteration (ms): {ms:.1f} | global batch size: 4 | "
                         "number of skipped iterations: 0 | number of nan iterations: 0 |\n")
        output.write("[2026-01-01 00:00:40.000000] saving checkpoint at iteration 3 to /tmp/ckpt\n")
        output.write("[2026-01-01 00:00:43.500000] successfully saved checkpoint from iteration 3\n")
        output.write("[after training is done] datetime: 2026-01-01 00:00:44.000000\n")
    return _run_result(run, log, warmup=1, wall_seconds=60, gpu_csv=None)


def test_comparison_uses_steady_tokens_and_reports_checkpoint_and_device_peaks(tmp_path):
    baseline = _benchmark(tmp_path / "one", ep=2, step_ms=(10000, 2000, 4000))
    alternative = _benchmark(tmp_path / "two", ep=1, step_ms=(10000, 1000, 2000))
    result = _compare_inputs(baseline, alternative)
    assert result["same_workload"] and result["steady_supervised_speedup"] == 2
    stats = baseline[0]
    assert stats["steady"]["step_p50_seconds"] == 3
    assert stats["steady"]["step_p95_seconds"] == pytest.approx(3.9)
    assert stats["steady"]["supervised_tokens"] == 20
    assert stats["all_native_steps"]["seconds"] == 16
    assert stats["training_loop_wall"]["seconds"] == 44
    assert stats["process_wall"]["seconds"] == 60
    assert stats["checkpoints"] == [{"iteration": 3, "seconds": 3.5}]
    assert stats["max_trace_allocated_gib"] == 2 and stats["max_trace_reserved_gib"] == 3


def test_backend_inclusive_timing_keeps_strategy_speedup_unset(tmp_path):
    baseline = _benchmark(tmp_path / "one", ep=2, step_ms=(10000, 2000, 4000))
    alternative = _benchmark(tmp_path / "two", ep=1, step_ms=(10000, 1000, 2000), backend="torch_fsdp2")
    result = _compare_inputs(baseline, alternative)
    assert result["same_workload"] and not result["same_backend"]
    assert result["runtime_differences"] == ["megatron_revision"]
    assert result["steady_supervised_speedup"] is None
    assert result["backend_inclusive_steady_supervised_throughput_ratio"] == 2


def test_different_real_microbatch_prevents_speedup(tmp_path):
    baseline = _benchmark(tmp_path / "one", ep=2, step_ms=(10000, 2000, 4000))
    alternative = _benchmark(tmp_path / "two", ep=1, step_ms=(10000, 1000, 2000), change_sample=True)
    result = _compare_inputs(baseline, alternative)
    assert not result["same_workload"] and result["steady_supervised_speedup"] is None
    assert result["sample_mismatches_by_field"] == {"pixels_hash": 1}
    assert result["first_sample_mismatch"] == {"rank": 1, "global_id": 4, "fields": ["pixels_hash"]}
