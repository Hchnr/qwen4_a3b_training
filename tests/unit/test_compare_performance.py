import hashlib
import json
from datetime import datetime

import pytest

from tools.compare_performance import _compare_inputs, _device_memory, _run_result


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


def test_benchmark_counts_variable_samples_and_contiguous_sample_ids(tmp_path):
    run = tmp_path / "run"
    _benchmark(run, ep=2, step_ms=(10000, 2000, 4000))
    config = run / "run_config.json"
    settings = json.loads(config.read_text())
    settings["settings"]["sft"].update(packing=True, fixed_length_padding=True, pack_token_budget=12)
    config.write_text(json.dumps(settings))
    for trace in (run / "trace").glob("*.jsonl"):
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        cursor = 0
        for slot, row in enumerate(rows):
            count = 1 + slot % 2
            samples = [dict(row, global_id=sample_id) for sample_id in range(cursor, cursor + count)]
            cursor += count
            lengths = [sample["sequence_length"] for sample in samples]
            pad = 12 - sum(lengths)
            row.update(num_questions=count, samples=samples, physical_sequence_length=12,
                       sequence_length=sum(lengths), padding_tokens=pad,
                       segment_lengths=[*lengths, *([pad] if pad else [])],
                       supervised_tokens=row["supervised_tokens"] * count, vision_tokens=count)
        trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result, _, _ = _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)
    assert result["questions_per_update"] is None
    assert result["all_native_steps"]["questions"] == 18
    assert result["steady"]["physical_tokens"] == 96

    rows[2]["samples"][0]["global_id"] += 1
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="invalid packed sample order"):
        _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)


def test_benchmark_counts_aligned_context_parallel_packs_once(tmp_path):
    run = tmp_path / "cp"
    _benchmark(run, ep=1, step_ms=(10000, 2000, 4000))
    config = run / "run_config.json"
    snapshot = json.loads(config.read_text())
    snapshot["world_size"] = 4
    settings = snapshot["settings"]
    settings["parallel"]["cp"] = 2
    settings["data"]["pack_segment_alignment"] = 4
    settings["sft"].update(packing=True, fixed_length_padding=True, pack_token_budget=12)
    config.write_text(json.dumps(snapshot))
    peer_dir = run / "trace" / "cp_rank_00001"
    peer_dir.mkdir()
    for path in (run / "trace").glob("dp_rank_*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            length = row["sequence_length"]
            row.update(num_questions=1, samples=[dict(row)], physical_sequence_length=12,
                       padding_tokens=12 - length, segment_lengths=[8, 4],
                       logical_segment_lengths=[length, 4])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        peers = [dict(row, cuda_peak_allocated=7 * 1024**3, cuda_peak_reserved=8 * 1024**3) for row in rows]
        (peer_dir / path.name).write_text("".join(json.dumps(row) + "\n" for row in peers))

    result, _, _ = _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)
    assert result["ordinary_dp"] == 2
    assert result["steady"]["physical_tokens"] == 96
    assert result["steady"]["nonpadding_tokens"] == 44
    assert result["steady"]["supervised_tokens"] == 20
    assert result["max_trace_allocated_gib"] == 7
    assert result["max_trace_reserved_gib"] == 8

    peer_path = peer_dir / "dp_rank_00000.jsonl"
    peers = [json.loads(line) for line in peer_path.read_text().splitlines()]
    peers[0]["pixels_hash"] = "a" * 64
    peer_path.write_text("".join(json.dumps(row) + "\n" for row in peers))
    with pytest.raises(ValueError, match="CP rank 1 has a different microbatch"):
        _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)

    original_path = run / "trace" / "dp_rank_00000.jsonl"
    original = [json.loads(line) for line in original_path.read_text().splitlines()]
    original[0]["segment_lengths"] = [6, 6]
    original_path.write_text("".join(json.dumps(row) + "\n" for row in original))
    with pytest.raises(ValueError, match="inconsistent packed segment alignment"):
        _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)


def test_benchmark_counts_tp_batches_once_and_memory_on_every_lane(tmp_path):
    run = tmp_path / "run"
    _benchmark(run, ep=2, step_ms=(10000, 2000, 4000))
    config = run / "run_config.json"
    snapshot = json.loads(config.read_text())
    snapshot["world_size"] = 4
    snapshot["settings"]["parallel"]["tp"] = 2
    config.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="expected ordinary DP ranks .*tp_rank_00001"):
        _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)
    peer_dir = run / "trace" / "tp_rank_00001"
    peer_dir.mkdir()
    for primary in (run / "trace").glob("*.jsonl"):
        rows = [json.loads(line) for line in primary.read_text().splitlines()]
        for row in rows:
            row.update(cuda_peak_allocated=4 * 2**30, cuda_peak_reserved=5 * 2**30)
        peer = peer_dir / primary.name
        peer.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result, _, _ = _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)
    assert result["all_native_steps"]["questions"] == 12
    assert result["max_trace_allocated_gib"] == 4 and result["max_trace_reserved_gib"] == 5

    rows[0]["pixels_hash"] = "f" * 64
    peer.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="TP rank 1 has a different microbatch"):
        _run_result(run, run / "native.log", warmup=1, wall_seconds=None, gpu_csv=None)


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


def test_prefetch_tuning_keeps_identical_microbatches_comparable(tmp_path):
    baseline = _benchmark(tmp_path / "one", ep=2, step_ms=(10000, 2000, 4000))
    alternative = _benchmark(tmp_path / "two", ep=2, step_ms=(10000, 1000, 2000))
    baseline[1]["settings"]["data"].update(physical_workers=0, prefetch_limit=0)
    alternative[1]["settings"]["data"].update(physical_workers=4, prefetch_limit=8)
    result = _compare_inputs(baseline, alternative)
    assert result["same_workload"] and result["steady_supervised_speedup"] == 2
    assert result["prefetch_setting_differences"] == ["settings.data.physical_workers", "settings.data.prefetch_limit"]


def test_qwen4_optimizations_compare_identical_microbatches(tmp_path):
    baseline = _benchmark(tmp_path / "one", ep=2, step_ms=(10000, 2000, 4000))
    alternative = _benchmark(tmp_path / "two", ep=2, step_ms=(10000, 1000, 2000))
    alternative[1]["settings"]["data"]["tp_batch_broadcast"] = True
    alternative[1]["settings"]["parallel"].update(megatron_fsdp_version=2, torch_fsdp2=False)
    alternative[1]["settings"]["train"].update(
        moe_ncclep=True, supervised_output=True, optimizer_offload_fraction=0.90,
        optimizer_release_cache=True, host_engram=True,
        torch_fsdp2_bf16_adam_moments=True, torch_fsdp2_adam_master_remainders=True,
        torch_fsdp2_forward_prefetch=False,
    )
    result = _compare_inputs(baseline, alternative)
    assert result["same_workload"] and result["steady_supervised_speedup"] == 2
    assert result["prefetch_setting_differences"] == ["settings.data.tp_batch_broadcast"]
    assert result["performance_setting_differences"] == [
        "settings.train.host_engram", "settings.train.moe_ncclep",
        "settings.train.optimizer_offload_fraction", "settings.train.supervised_output",
        "settings.train.torch_fsdp2_adam_master_remainders", "settings.train.torch_fsdp2_bf16_adam_moments",
    ]


@pytest.mark.parametrize("suffix", ["", " MiB"])
def test_device_memory_accepts_both_nvidia_smi_csv_formats(tmp_path, suffix):
    path = tmp_path / "gpu.csv"
    path.write_text(f"index, memory.used [MiB]\n0, 100{suffix}\n1, 250{suffix}\n0, 300{suffix}\n")
    phases = {"setup": [(None, datetime(2026, 1, 1))]}
    assert _device_memory(path, 2, phases=phases) == {"max_used_mib": 300, "by_gpu_mib": {0: 300, 1: 250}}


def test_device_memory_splits_setup_steady_and_saves_using_native_timestamps(tmp_path):
    run = tmp_path / "run"
    _benchmark(run, ep=2, step_ms=(10000, 2000, 4000))
    log = run / "native.log"
    content = log.read_text(encoding="utf-8")
    marker = " [2026-01-01 00:00:03.000000] iteration"
    log.write_text(content.replace(marker, (
        "[2026-01-01 00:00:02.200000] saving checkpoint at iteration 2 to /tmp/ckpt\n"
        "[2026-01-01 00:00:02.800000] successfully saved checkpoint from iteration 2\n"
        + marker
    )), encoding="utf-8")
    csv_path = tmp_path / "gpu.csv"
    csv_path.write_text(
        "timestamp, index, memory.used [MiB]\n"
        "2025/12/31 23:59:59.123, 0, 79000 MiB\n"
        "2025/12/31 23:59:59.999, 1, 78000 MiB\n"
        "2026/01/01 00:00:00.750, 0, 63000 MiB\n"
        "2026/01/01 00:00:01.500, 0, 30200 MiB\n"
        "2026/01/01 00:00:02.100, 1, 30300 MiB\n"
        "2026/01/01 00:00:02.500, 0, 45000 MiB\n"
        "2026/01/01 00:00:40.001, 1, 44000 MiB\n"
        "unknown, 1, 79500 MiB\n",
        encoding="utf-8",
    )
    result, _, _ = _run_result(run, log, warmup=1, wall_seconds=None, gpu_csv=csv_path)
    memory = result["sampled_device_memory"]
    assert memory["max_used_mib"] == 79500
    assert memory["by_gpu_mib"] == {0: 79000, 1: 79500}
    assert memory["phases"] == {
        "setup": {"max_used_mib": 79000, "by_gpu_mib": {0: 79000, 1: 78000}, "sample_count": 2},
        "steady": {"max_used_mib": 30300, "by_gpu_mib": {0: 30200, 1: 30300}, "sample_count": 2},
        "checkpoint": {"max_used_mib": 45000, "by_gpu_mib": {0: 45000, 1: 44000}, "sample_count": 2},
    }


def test_paired_layout_compares_original_pack_identity_not_physical_ga(tmp_path):
    baseline = _benchmark(tmp_path / 'base-pair', ep=1, step_ms=(10000, 2000, 4000))
    candidate = _benchmark(tmp_path / 'candidate-pair', ep=1, step_ms=(10000, 1000, 2000))
    for info, snapshot, _ in (baseline, candidate):
        info.update(world_size=8, ordinary_dp=8, global_batch_size=32, logical_pack_slots_per_rank=4)
        snapshot['settings']['sft']['pack_token_budget'] = 16128
    baseline[0]['gradient_accumulation'] = 4
    candidate[0]['gradient_accumulation'] = 2
    baseline[1]['settings']['train'].update(micro_batch_size=1, pair_fixed_packs=False)
    candidate[1]['settings']['train'].update(micro_batch_size=2, pair_fixed_packs=True)
    result = _compare_inputs(baseline, candidate)
    assert result['same_workload'] and result['steady_supervised_speedup'] == 2
    assert result['performance_setting_differences'] == ['settings.train.micro_batch_size', 'settings.train.pair_fixed_packs']
    candidate[2][(0,0)]['pixels_hash'] = 'f' * 64
    mismatch = _compare_inputs(baseline, candidate)
    assert not mismatch['same_workload'] and mismatch['steady_supervised_speedup'] is None


def test_unvalidated_paired_layout_does_not_hide_ga_difference(tmp_path):
    baseline = _benchmark(tmp_path / 'base-wrong', ep=1, step_ms=(10000, 2000, 4000))
    candidate = _benchmark(tmp_path / 'candidate-wrong', ep=1, step_ms=(10000, 1000, 2000))
    candidate[1]['settings']['train']['pair_fixed_packs'] = True
    candidate[0]['gradient_accumulation'] = 1
    assert not _compare_inputs(baseline, candidate)['same_workload']
