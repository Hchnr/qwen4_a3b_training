#!/usr/bin/env python3
"""Compare distributed training speed on committed Action58 microbatches."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

from qwen_sft.data.reference_packs import validate_pack_coordinates
from qwen_sft.sft.pack_geometry import validate_packed_segments


_TRACE_NAME = re.compile(r"dp_rank_(\d{5,})\.jsonl\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_DATETIME = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?"
_LOG_TIMESTAMP = re.compile(rf"^\s*\[({_DATETIME})\]")
_STEP = re.compile(
    r"\biteration\s+(\d+)/\s*(\d+)\s*\| consumed samples:\s*(\d+) .*?"
    r"elapsed time per iteration \(ms\):\s*([\d.]+).*?global batch size:\s*(\d+)"
    r".*?number of skipped iterations:\s*(\d+)\s*\| number of nan iterations:\s*(\d+)"
)
_CHECKPOINT = re.compile(
    rf"\[(?P<time>{_DATETIME})\]\s*"
    r"(?P<event>saving checkpoint at|successfully saved checkpoint from) iteration\s+(?P<step>\d+)\b"
)
_TIMING_NOTES = {
    "native_step_seconds": "Megatron interval-time per logged update. Includes input wait and training synchronization. "
                           "Megatron stops this timer around checkpoint saves.",
    "training_loop_wall_seconds": "Elapsed time between native before/after training markers. Includes warmup and "
                                  "anything between those markers, including observed checkpoint saves there.",
    "process_wall_seconds": "Optional caller-measured elapsed time for the torchrun process.",
    "checkpoint_seconds": "Elapsed time between Megatron's save-start and save-complete messages; "
                          "excludes work outside those messages.",
    "cuda_trace_peaks": "Cumulative PyTorch allocated/reserved peaks sampled on ordinary DP trace-writing ranks.",
    "sampled_device_memory": "Optional nvidia-smi device memory peak, including other device allocations and processes. "
                             "Timestamped phases cover setup before training, post-warmup steps, and observed saves. "
                             "Checkpoint samples are excluded from the steady phase and phase sample counts count device rows.",
}
_HASH_FIELDS = ("key", "input_ids_hash", "labels_hash", "mask_hash", "pixels_hash")
_SAMPLE_FIELDS = (*_HASH_FIELDS, "source", "epoch", "position", "index", "worker", "chunk", "grid",
                  "sequence_length", "supervised_tokens", "vision_tokens")
_PACK_FIELDS = ("num_questions", "physical_sequence_length", "padding_tokens",
                "segment_lengths", "logical_segment_lengths", "samples")
_PARALLEL_STRATEGY_FIELDS = frozenset({"ep", "etp", "megatron_fsdp"})
_PREFETCH_FIELDS = frozenset({"physical_workers", "prefetch_limit", "tp_batch_broadcast", "precompute_mrope", "balance_fixed_packs", "fixed_device_inputs", "fixed_device_input_slots", "host_vision_grid", "host_vision_frame_offsets"})
_PERFORMANCE_TRAIN_FIELDS = frozenset({
    "compile", "dynamo_recompile_limit", "compile_hyper_connections", "activation_recompute", "decoder_recompute_layers",
    "decoder_recompute_group_size", "decoder_recompute_gdn_only", "decoder_retain_mlp_layers", "decoder_retain_mlp_positions", "decoder_retain_mixer_positions", "gdn_input_replay_positions", "gdn_core_recompute_positions", "reuse_terminal_mixer_output", "recompute_retained_swiglu", "recompute_retained_ffn_norm",
    "ddp_bf16_grad_buffer", "ddp_overlap_communication", "vision_dp_when_cp",
    "cache_mlp_fc2_replay", "supervised_output", "fused_wgrad", "host_engram", "moe_ncclep", "moe_flex_dispatcher", "overlap_expert_wgrad",
    "packed_gdn_metadata", "packed_gdn_cuda_conv", "fused_gdn_input", "fused_language_absolute_rope", "gdn_flashqla", "reuse_gdn_state",
    "vision_flash_attention", "vision_fa3", "cut_cross_entropy", "head_ce_chunk_rows", "masked_head_chunk_rows",
    "skip_masked_head_backward_unshard", "dp_vocabulary_head", "defer_masked_loss_validation",
    "torch_fsdp2_single_weight_all_gather", "torch_fsdp2_direct_fc2_positions", "attention_core_recompute_positions",
    "optimizer_offload_fraction", "optimizer_release_cache", "overlap_cpu_optimizer_d2h_h2d",
    "overlap_shared_expert", "torch_fsdp2_bf16_adam_moments", "torch_fsdp2_adam_master_remainders",
    "torch_fsdp2_forward_prefetch", "defer_output_backward_prefetch", "torch_fsdp2_engram_count_prefetch", "torch_fsdp2_accumulate_dense_layers",
    "torch_fsdp2_accumulate_output_layer", "torch_fsdp2_accumulate_vision_layers", "torch_fsdp2_vision_stack", "prewarm_fsdp2_scalar_collectives",
})
_BACKEND_SPECIFIC_FIELDS = {
    "model": frozenset({"ple_embedding_sharding"}),
    "train": frozenset({"save_interval", "async_save", "strict_dataloader_state_load"}),
}
_LEGACY_DEFAULTS = {
    "parallel": {"megatron_fsdp_version": 2, "torch_fsdp2": False},
    "data": {"tp_batch_broadcast": False, "precompute_mrope": False, "balance_fixed_packs": False,
             "fixed_device_inputs": False, "fixed_device_input_slots": 2, "host_vision_grid": False, "host_vision_frame_offsets": False},
    "train": {
        "compile_hyper_connections": False, "dynamo_recompile_limit": None, "decoder_recompute_layers": None, "decoder_recompute_group_size": None, "decoder_recompute_gdn_only": False,
        "decoder_retain_mlp_layers": 0, "decoder_retain_mlp_positions": [], "decoder_retain_mixer_positions": [], "gdn_input_replay_positions": [], "gdn_core_recompute_positions": [], "reuse_terminal_mixer_output": False, "recompute_retained_swiglu": False, "recompute_retained_ffn_norm": False,
        "ddp_bf16_grad_buffer": False, "ddp_overlap_communication": False, "cut_cross_entropy": False, "head_ce_chunk_rows": 0, "masked_head_chunk_rows": 0, "skip_masked_head_backward_unshard": False,
        "dp_vocabulary_head": False, "defer_masked_loss_validation": False, "torch_fsdp2_direct_fc2_positions": [],
        "cache_mlp_fc2_replay": False, "supervised_output": False, "fused_wgrad": False, "host_engram": False,
        "moe_ncclep": False, "moe_flex_dispatcher": None,
        "overlap_expert_wgrad": False, "packed_gdn_metadata": False, "fused_gdn_input": False,
        "gdn_flashqla": False, "reuse_gdn_state": False, "vision_flash_attention": False,
        "optimizer_offload_fraction": 1.0, "optimizer_release_cache": True,
        "overlap_shared_expert": False, "torch_fsdp2_bf16_adam_moments": False,
        "torch_fsdp2_adam_master_remainders": False,
        "torch_fsdp2_forward_prefetch": False, "defer_output_backward_prefetch": False, "torch_fsdp2_engram_count_prefetch": False,
        "torch_fsdp2_accumulate_dense_layers": 0, "torch_fsdp2_accumulate_vision_layers": False,
        "torch_fsdp2_accumulate_output_layer": False, "torch_fsdp2_vision_stack": False,
        "prewarm_fsdp2_scalar_collectives": False,
    },
}


def _integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _positive(value, field):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return value


def _geometry(snapshot):
    settings = snapshot["settings"]
    world = _integer(snapshot["world_size"], "world_size", 1)
    ga = _integer(snapshot["gradient_accumulation"], "gradient_accumulation", 1)
    model_parallel = math.prod(_integer(settings["parallel"][axis], axis, 1) for axis in ("tp", "pp", "cp"))
    dp, remainder = divmod(world, model_parallel)
    mbs = _integer(settings["train"]["micro_batch_size"], "micro_batch_size", 1)
    batch = _integer(settings["train"]["global_batch_size"], "global_batch_size", 1)
    paired = settings["train"].get("pair_fixed_packs", False)
    if type(paired) is not bool or remainder or mbs != (2 if paired else 1) or batch != dp * ga * mbs:
        raise ValueError("expected DP × physical GA × packs per call global batch size")
    if paired and (dp, ga, batch, settings.get("sft", {}).get("pack_token_budget"),
                   settings.get("data", {}).get("mode"), settings.get("data", {}).get("balance_fixed_packs")) != (8, 2, 32, 16128, "fixed", True):
        raise ValueError("paired performance requires the supported DP8/GA2 four-slot fixed-pack geometry")
    return dp, ga * mbs, batch


def _read_steps(log, plan_steps, batch, warmup):
    steps, step_timestamps, markers = {}, {}, {}
    checkpoint_starts, checkpoint_seconds, checkpoint_windows = {}, [], []
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = _STEP.search(line)
            if match:
                step, planned, consumed = map(int, match.groups()[:3])
                milliseconds = float(match[4])
                size, skipped, nonfinite = map(int, match.groups()[4:])
                if (step != len(steps) + 1 or planned != plan_steps or consumed != step * batch
                        or size != batch or skipped or nonfinite):
                    raise ValueError(f"inconsistent benchmark step {step}; require one log per successful update from step 1")
                steps[step] = _positive(milliseconds, "step time in ms") / 1000
                timestamp = _LOG_TIMESTAMP.match(line)
                if timestamp:
                    step_timestamps[step] = datetime.fromisoformat(timestamp[1])
            for tag, name in (("[before the start of training step] datetime: ", "start"),
                              ("[after training is done] datetime: ", "finish")):
                if tag in line:
                    if name in markers:
                        raise ValueError(f"multiple {name} markers in {log}")
                    markers[name] = datetime.fromisoformat(line.partition(tag)[2].strip())
            match = _CHECKPOINT.search(line)
            if match:
                step = int(match["step"])
                time = datetime.fromisoformat(match["time"])
                if match["event"].startswith("saving"):
                    if step in checkpoint_starts:
                        raise ValueError(f"duplicate checkpoint start for step {step}")
                    checkpoint_starts[step] = time
                else:
                    if step not in checkpoint_starts or time < checkpoint_starts[step]:
                        raise ValueError(f"checkpoint end precedes start for step {step}")
                    begin = checkpoint_starts.pop(step)
                    checkpoint_seconds.append({"iteration": step, "seconds": (time - begin).total_seconds()})
                    checkpoint_windows.append((begin, time))
    if not steps or checkpoint_starts:
        raise ValueError("benchmark log is missing per-step measurements or has an incomplete checkpoint save")
    training_wall = None
    if {"start", "finish"} <= markers.keys():
        training_wall = _positive((markers["finish"] - markers["start"]).total_seconds(), "training loop wall seconds")
    # A save can occur between two measured steps. Classify its device samples first.
    windows = {"checkpoint": checkpoint_windows} if checkpoint_windows else {}
    start = markers.get("start")
    # nvidia-smi supplies local timestamps with no explicit offset.
    if start is not None and start.tzinfo is None:
        windows["setup"] = [(None, start)]
    else:
        start = None
    steady_start, steady_end = step_timestamps.get(warmup) if warmup else start, step_timestamps.get(len(steps))
    if steady_start is not None and steady_end is not None and steady_start <= steady_end:
        windows["steady"] = [(steady_start, steady_end)]
    return steps, checkpoint_seconds, training_wall, windows


def _trace_rows(run, dp, ga, steps, samples_per_microbatch=1, *, pack_token_budget=None,
                tp_rank=0, cp_rank=0, text_only=False, segment_alignment=1, reference_dp=None):
    directory = run / "trace"
    if tp_rank:
        directory /= f"tp_rank_{tp_rank:05d}"
    if cp_rank:
        directory /= f"cp_rank_{cp_rank:05d}"
    rank_paths = {}
    for path in directory.glob("dp_rank_*.jsonl"):
        match = _TRACE_NAME.fullmatch(path.name)
        if match is None or int(match[1]) in rank_paths:
            raise ValueError(f"invalid or duplicate trace filename {path}")
        rank_paths[int(match[1])] = path
    if rank_paths.keys() != set(range(dp)):
        raise ValueError(f"expected ordinary DP ranks 0 through {dp - 1} in {directory}, found {sorted(rank_paths)}")

    rows = {}
    for rank, path in sorted(rank_paths.items()):
        next_samples = Counter()
        with path.open(encoding="utf-8") as stream:
            for slot, line in enumerate(stream):
                sample = json.loads(line)
                if not isinstance(sample, dict):
                    raise ValueError(f"expected a trace object at {path}:{slot + 1}")
                if sample.get("pair_isolation_perturbation"):
                    raise ValueError("perturbed isolation diagnostics are not performance runs")
                missing = set(_SAMPLE_FIELDS) - sample.keys()
                if missing:
                    raise ValueError(f"missing sample fields {sorted(missing)} at {path}:{slot + 1}")
                step = slot // ga + 1
                expected = {"rank": rank, "global_id": slot, "iteration": step, "optimizer_step": step}
                if step > steps or any(_integer(sample[name], name) != value for name, value in expected.items()):
                    raise ValueError(f"invalid or out-of-order row at {path}:{slot + 1}")
                for key in _HASH_FIELDS:
                    if type(sample[key]) is not str or _DIGEST.fullmatch(sample[key]) is None:
                        raise ValueError(f"invalid {key} at {path}:{slot + 1}")
                sequence = _integer(sample["sequence_length"], "sequence_length", 1)
                supervised = _integer(sample["supervised_tokens"], "supervised_tokens", 1)
                vision = _integer(sample["vision_tokens"], "vision_tokens", 0 if text_only else 1)
                if (text_only and vision) or supervised + vision > sequence:
                    raise ValueError(f"inconsistent token counts at {path}:{slot + 1}")
                questions = _integer(sample.get("num_questions", 1), "num_questions", 1)
                physical = _integer(sample.get("physical_sequence_length", sequence), "physical_sequence_length", 1)
                padding = _integer(sample.get("padding_tokens", 0), "padding_tokens")
                if ((samples_per_microbatch is not None and questions != samples_per_microbatch)
                        or physical != sequence + padding):
                    raise ValueError(f"inconsistent packed sample or padding counts at {path}:{slot + 1}")
                if pack_token_budget is not None and physical != pack_token_budget:
                    raise ValueError(f"packed batch differs from the token budget at {path}:{slot + 1}")
                sample_rank, _ = validate_pack_coordinates(sample, rank, slot, dp, reference_dp)
                if samples_per_microbatch != 1:
                    first_sample = next_samples[sample_rank]
                    samples = sample.get("samples")
                    if not isinstance(samples, list) or len(samples) != questions or any(
                        not isinstance(row, dict) or (row.get("rank"), row.get("global_id")) != (sample_rank, first_sample + index)
                        for index, row in enumerate(samples)
                    ):
                        raise ValueError(f"invalid packed sample order at {path}:{slot + 1}")
                    lengths = [_integer(row["sequence_length"], "packed sample length", 1) for row in samples]
                    try:
                        validate_packed_segments(sample, lengths, segment_alignment)
                    except ValueError as exc:
                        raise ValueError(f"{exc} at {path}:{slot + 1}") from exc
                    if any(sample[field] != sum(_integer(row[field], field, 0 if text_only and field == "vision_tokens" else 1) for row in samples)
                           for field in ("supervised_tokens", "vision_tokens")):
                        raise ValueError(f"inconsistent packed labels at {path}:{slot + 1}")
                elif sample.get("samples") is not None:
                    raise ValueError(f"unexpected packed samples at {path}:{slot + 1}")
                next_samples[sample_rank] += questions
                allocated = _integer(sample["cuda_peak_allocated"], "cuda_peak_allocated", 1)
                reserved = _integer(sample["cuda_peak_reserved"], "cuda_peak_reserved", 1)
                if allocated > reserved:
                    raise ValueError(f"allocated CUDA peak exceeds reserved peak at {path}:{slot + 1}")
                rows[rank, slot] = sample
        if (rank, steps * ga - 1) not in rows:
            raise ValueError(f"missing committed microbatches in {path}")
    return rows


def _throughput(rows, seconds):
    questions = sum(row.get("num_questions", 1) for row in rows)
    nonpadding = sum(row["sequence_length"] for row in rows)
    padding = sum(row.get("padding_tokens", 0) for row in rows)
    physical = nonpadding + padding
    supervised = sum(row["supervised_tokens"] for row in rows)
    return {
        "seconds": seconds, "questions": questions, "physical_tokens": physical, "supervised_tokens": supervised,
        "nonpadding_tokens": nonpadding, "padding_tokens": padding, "padding_fraction": padding / physical,
        "questions_per_second": questions / seconds,
        "physical_tokens_per_second": physical / seconds,
        "nonpadding_tokens_per_second": nonpadding / seconds,
        "supervised_tokens_per_second": supervised / seconds,
    }


def _percentile95(durations):
    ordered = sorted(durations)
    position = 0.95 * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _device_memory(path, world, *, phases=None):
    peaks, phase_peaks, phase_counts = {}, {}, Counter()
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            device = _integer(int(row["index"]), "GPU index")
            used = _integer(int(row["memory.used [MiB]"].strip().removesuffix(" MiB")), "GPU used memory")
            peaks[device] = max(peaks.get(device, 0), used)
            if not phases or not row.get("timestamp"):
                continue
            try:
                timestamp = datetime.fromisoformat(row["timestamp"].strip().replace("/", "-", 2))
            except ValueError:
                continue
            if timestamp.tzinfo is not None:
                continue
            for phase, windows in phases.items():
                if any(timestamp < end if begin is None else begin <= timestamp <= end for begin, end in windows):
                    devices = phase_peaks.setdefault(phase, {})
                    devices[device] = max(devices.get(device, 0), used)
                    phase_counts[phase] += 1
                    break
    if len(peaks) != world:
        raise ValueError(f"expected {world} sampled GPUs in {path}, found {len(peaks)}")
    result = {"max_used_mib": max(peaks.values()), "by_gpu_mib": dict(sorted(peaks.items()))}
    if phase_peaks:
        result["phases"] = {name: {"max_used_mib": max(devices.values()), "by_gpu_mib": dict(sorted(devices.items())),
                                   "sample_count": phase_counts[name]}
                            for name, devices in phase_peaks.items()}
    return result


def _run_result(run, native_log, warmup, wall_seconds, gpu_csv):
    snapshot = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    settings = snapshot["settings"]
    backend = snapshot.get("backend", "megatron")
    if not isinstance(backend, str) or not backend:
        raise ValueError("run_config.json backend must be a nonempty string")
    dp, ga, batch = _geometry(snapshot)
    sft = settings.get("sft", {})
    pack_budget = sft.get("pack_token_budget")
    if pack_budget is not None:
        _integer(pack_budget, "pack_token_budget", 1)
        questions = None
    else:
        questions = _integer(sft.get("samples_per_pack"), "samples_per_pack", 2) if sft.get("packing") else 1
    plan = _integer(settings["train"]["train_iters"], "train_iters", 1)
    _integer(warmup, "warmup steps")
    steps, checkpoints, loop_seconds, memory_phases = _read_steps(native_log, plan, batch, warmup)
    completed = (run / "completed" / f"iteration-{len(steps):07d}.json").is_file()
    if not completed and (len(steps) != plan or loop_seconds is None):
        raise ValueError("need a finished training log or a complete checkpoint for the final measured step")
    if warmup >= len(steps):
        raise ValueError(f"require at least one measured step after {warmup} warmup steps")
    reference_dp = settings["data"].get("fixed_pack_reference_dp")
    if reference_dp is not None and (
        _integer(reference_dp, "fixed_pack_reference_dp", 1) != 8 or batch % reference_dp
        or settings["data"].get("mode") != "fixed" or settings["data"].get("pack_segment_alignment") != 4
        or pack_budget is None
    ):
        raise ValueError("invalid fixed pack reference topology or packing settings")
    trace_settings = {
        "reference_dp": reference_dp,
        "samples_per_microbatch": questions,
        "pack_token_budget": pack_budget,
        "text_only": settings.get("model", {}).get("text_only", False),
        "segment_alignment": _integer(settings["data"].get("pack_segment_alignment", 1), "pack_segment_alignment", 1),
    }
    rows = _trace_rows(run, dp, ga, len(steps), **trace_settings)
    device_rows = list(rows.values())
    for tp_rank in range(settings["parallel"]["tp"]):
        for cp_rank in range(settings["parallel"]["cp"]):
            if tp_rank == cp_rank == 0:
                continue
            peer_rows = _trace_rows(run, dp, ga, len(steps), tp_rank=tp_rank, cp_rank=cp_rank, **trace_settings)
            for slot, row in rows.items():
                if any(row.get(field) != peer_rows[slot].get(field) for field in (*_SAMPLE_FIELDS, *_PACK_FIELDS)):
                    lane = f"TP rank {tp_rank}, CP rank {cp_rank}" if cp_rank else f"TP rank {tp_rank}"
                    raise ValueError(f"{lane} has a different microbatch at DP rank and slot {slot}")
            device_rows.extend(peer_rows.values())
    steady = [row for row in rows.values() if row["iteration"] > warmup]
    durations = [seconds for step, seconds in steps.items() if step > warmup]
    timings = _throughput(steady, math.fsum(durations))
    timings.update(steps=len(durations), step_p50_seconds=median(durations), step_p95_seconds=_percentile95(durations))
    all_rows = list(rows.values())
    report = {
        "status": "PASS", "run": str(run), "native_log": str(native_log), "backend": backend,
        "strategy_settings": settings["parallel"],
        "prefetch_settings": {key: settings["data"][key] for key in sorted(_PREFETCH_FIELDS) if key in settings["data"]},
        "world_size": snapshot["world_size"], "ordinary_dp": dp,
        "gradient_accumulation": snapshot["gradient_accumulation"], "logical_pack_slots_per_rank": ga,
        "packs_per_model_call": settings["train"]["micro_batch_size"], "global_batch_size": batch,
        "samples_per_microbatch": questions, "questions_per_update": batch * questions if questions else None,
        "steps": len(steps), "warmup_steps": warmup, "step_seconds": steps, "steady": timings,
        "all_native_steps": _throughput(all_rows, math.fsum(steps.values())),
        "training_loop_wall": _throughput(all_rows, loop_seconds) if loop_seconds else None,
        "process_wall": _throughput(all_rows, _positive(wall_seconds, "process wall seconds"))
                        if wall_seconds is not None else None,
        "checkpoints": checkpoints, "checkpoint_total_seconds": math.fsum(save["seconds"] for save in checkpoints),
        "max_trace_allocated_gib": max(row["cuda_peak_allocated"] for row in device_rows) / 1024**3,
        "max_trace_reserved_gib": max(row["cuda_peak_reserved"] for row in device_rows) / 1024**3,
        "sampled_device_memory": _device_memory(gpu_csv, snapshot["world_size"], phases=memory_phases)
                                 if gpu_csv is not None else None,
        "megatron_revision": snapshot.get("megatron_revision"), "packages": snapshot.get("packages"),
        "code_sha256": snapshot.get("code_sha256"),
    }
    return report, snapshot, rows


def _qwen38_mfu(report, snapshot, rows, peak_bf16_tflops):
    """Estimate useful forward and backward FLOPs for dense Qwen3.5/Qwen3.8 SFT."""
    from qwen_sft.assets import DENSE_HF_REVISIONS, inspect_weights, verify_model_assets

    model = snapshot["settings"]["model"]
    if model["hf_revision"] not in DENSE_HF_REVISIONS or model["trainable"] != "all":
        raise ValueError("MFU accounting requires a pinned dense Qwen3.5/Qwen3.8 full SFT model")
    root = Path(model["hf_path"])
    verify_model_assets(root, model["hf_revision"])
    cfg = json.loads((root / "config.json").read_text())
    text, vision = cfg["text_config"], cfg["vision_config"]
    weights = {name: math.prod(record.shape) for name, record in inspect_weights(root).items()
               if len(record.shape) >= 2}
    sizes = Counter()
    for name, count in weights.items():
        if name.startswith("model.language_model.layers."):
            sizes[name.split(".")[4]] += count
        elif name.startswith(("model.visual.blocks.", "model.visual.patch_embed.")):
            sizes["vision_patches"] += count
        elif name.startswith("model.visual.merger."):
            sizes["vision_merger"] += count
    full_attention = text["layer_types"].count("full_attention")
    linear_attention = text["layer_types"].count("linear_attention")
    query_channels = text["num_attention_heads"] * text["head_dim"]
    gdn_state_size = text["linear_num_value_heads"] * text["linear_key_head_dim"] * text["linear_value_head_dim"]
    layer_types = (full_attention, linear_attention)
    if not full_attention or not linear_attention or not all(
        sizes[name] for name in ("mlp", "linear_attn", "self_attn", "vision_patches", "vision_merger")
    ):
        raise ValueError("Unexpected dense model weights or layer types")

    warmup = report["warmup_steps"]
    steady_rows = [row for row in rows.values() if row["iteration"] > warmup]
    tokens = sum(row["sequence_length"] for row in steady_rows)
    samples = [sample for row in steady_rows for sample in row.get("samples", [row])]
    compact_head = snapshot["settings"]["train"].get("supervised_output", False)
    projected_rows = sum(row["supervised_tokens"] for row in steady_rows) if compact_head else tokens
    causal_pairs = sum(sample["sequence_length"] * (sample["sequence_length"] + 1) // 2 for sample in samples)
    patch_counts = [math.prod(grid) for sample in samples for grid in sample["grid"]]
    merge_tokens = sum(patch_counts) // vision["spatial_merge_size"]**2
    useful = {
        "dense_mlp": 6 * sizes["mlp"] * tokens,
        "gdn": (6 * sizes["linear_attn"] + 21 * linear_attention * gdn_state_size) * tokens,
        "language_attention": 6 * sizes["self_attn"] * tokens + 12 * full_attention * query_channels * causal_pairs,
        "lm_head": 6 * weights["lm_head.weight"] * projected_rows,
        "vision": (6 * (sizes["vision_patches"] * sum(patch_counts) + sizes["vision_merger"] * merge_tokens)
                   + 12 * vision["depth"] * vision["hidden_size"] * sum(n**2 for n in patch_counts)),
    }
    total = sum(useful.values())
    seconds = math.fsum(seconds for step, seconds in report["step_seconds"].items() if step > warmup)
    return {
        "useful_mfu_percent": 100 * total / (peak_bf16_tflops * 1e12 * report["world_size"] * seconds),
        "useful_tflop_sum": total / 1e12,
        "peak_bf16_tflops_per_gpu": peak_bf16_tflops,
        "useful_flops_share_percent": {name: 100 * count / total for name, count in useful.items()},
        "timed_seconds_sum": seconds,
        "lm_head_rows": "supervised" if compact_head else "nonpadding",
        "lm_head_tokens": projected_rows,
        "method": "6 FLOPs per dense weight application, 12 per attention pair and query channel, "
                  "21 per recurrent GDN state element per token. Includes real vision grids. "
                  "Excludes text padding, replay, normalization and elementwise kernels.",
    }


def _compare_inputs(left, right):
    left_info, left_snapshot, left_rows = left
    right_info, right_snapshot, right_rows = right
    same_backend = left_info["backend"] == right_info["backend"]
    pair_flags = (left_snapshot["settings"]["train"].get("pair_fixed_packs", False),
                  right_snapshot["settings"]["train"].get("pair_fixed_packs", False))
    paired_layout = (set(pair_flags) == {False, True} and
                     all(info.get("world_size") == 8 and info.get("ordinary_dp") == 8
                         and info.get("global_batch_size") == 32 and info.get("logical_pack_slots_per_rank") == 4
                         for info in (left_info, right_info)) and
                     all(snap["settings"].get("sft", {}).get("pack_token_budget") == 16128
                         for snap in (left_snapshot, right_snapshot)))
    left_ref = left_snapshot["settings"].get("data", {}).get("fixed_pack_reference_dp")
    shared_reference = left_ref is not None and left_ref == right_snapshot["settings"].get("data", {}).get("fixed_pack_reference_dp")
    layout_fields = ("world_size", "global_batch_size", "steps")
    if shared_reference:
        # Both traces were validated against this mapping, including all document identities.
        left_rows = {(r["reference_dp_rank"], r["reference_global_id"]): r for r in left_rows.values()}
        right_rows = {(r["reference_dp_rank"], r["reference_global_id"]): r for r in right_rows.values()}
    elif paired_layout:
        layout_fields += ("ordinary_dp", "logical_pack_slots_per_rank")
    else:
        layout_fields += ("ordinary_dp", "gradient_accumulation")
    differences = [name for name in layout_fields if left_info[name] != right_info[name]]
    runtime_differences = [name for name in ("megatron_revision", "packages", "code_sha256")
                           if left_info[name] != right_info[name]]
    backend_differences = []
    prefetch_differences = []
    performance_differences = []
    left_cfg, right_cfg = left_snapshot["settings"], right_snapshot["settings"]
    for group in sorted(left_cfg.keys() | right_cfg.keys()):
        first, second = left_cfg.get(group, {}), right_cfg.get(group, {})
        if isinstance(first, dict) and isinstance(second, dict):
            defaults = _LEGACY_DEFAULTS.get(group, {})
            for key in sorted(first.keys() | second.keys()):
                if (first.get(key, defaults.get(key)) == second.get(key, defaults.get(key))
                        or (group == "parallel" and (key in _PARALLEL_STRATEGY_FIELDS or shared_reference and key == "cp"))):
                    continue
                field = f"settings.{group}.{key}"
                if group == "data" and key in _PREFETCH_FIELDS:
                    prefetch_differences.append(field)
                elif group == "train" and (key in _PERFORMANCE_TRAIN_FIELDS or
                                           paired_layout and key in ("micro_batch_size", "pair_fixed_packs")):
                    performance_differences.append(field)
                elif not same_backend and key in _BACKEND_SPECIFIC_FIELDS.get(group, ()):
                    backend_differences.append(field)
                else:
                    differences.append(field)
        elif first != second:
            differences.append(f"settings.{group}")
    common = left_rows.keys() & right_rows.keys()
    mismatches = Counter()
    first_mismatch = None
    for rank, slot in sorted(common):
        first, second = left_rows[rank, slot], right_rows[rank, slot]
        fields = [key for key in (*_SAMPLE_FIELDS, *_PACK_FIELDS) if first.get(key) != second.get(key)]
        mismatches.update(fields)
        if fields and first_mismatch is None:
            first_mismatch = {"rank": rank, "global_id": slot, "fields": fields}
    matched = not differences and left_rows.keys() == right_rows.keys() and not mismatches
    ratio = (right_info["steady"]["supervised_tokens_per_second"]
             / left_info["steady"]["supervised_tokens_per_second"]) if matched else None
    return {
        "same_workload": matched, "setting_differences": differences, "compared_microbatches": len(common),
        "same_backend": same_backend, "backend_setting_differences": backend_differences,
        "prefetch_setting_differences": prefetch_differences,
        "performance_setting_differences": performance_differences,
        "runtime_differences": runtime_differences,
        "unpaired_microbatches": len(left_rows.keys() ^ right_rows.keys()), "sample_mismatches_by_field": dict(mismatches),
        "first_sample_mismatch": first_mismatch,
        "steady_supervised_speedup": ratio if same_backend and not runtime_differences else None,
        "backend_inclusive_steady_supervised_throughput_ratio": ratio if not same_backend else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=3, action="append", required=True, metavar=("LABEL", "RUN_DIR", "NATIVE_LOG"),
                        help="repeat once per run, starting with the baseline")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--wall-seconds", nargs=2, action="append", default=[], metavar=("LABEL", "SECONDS"))
    parser.add_argument("--gpu-csv", nargs=2, action="append", default=[], metavar=("LABEL", "NVIDIA_SMI_CSV"))
    parser.add_argument("--peak-bf16-tflops", type=float, help="Dense BF16 peak per GPU for the Qwen MFU estimate")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    labels = [run[0] for run in args.run]
    wall_seconds, gpu_csv = dict(args.wall_seconds), dict(args.gpu_csv)
    for entries in (args.wall_seconds, args.gpu_csv):
        if len({key for key, _ in entries}) != len(entries) or any(key not in labels for key, _ in entries):
            parser.error("optional measurements need unique labels matching --run")
    if len(set(labels)) != len(labels) or args.warmup_steps < 0:
        parser.error("run labels must be unique and warmup steps must be nonnegative")

    report = {"status": "PASS", "baseline": labels[0], "timing_notes": _TIMING_NOTES, "runs": {}, "comparisons": {}}
    successful = {}
    for label, run, log in args.run:
        try:
            wall = float(wall_seconds[label]) if label in wall_seconds else None
            csv_path = Path(gpu_csv[label]) if label in gpu_csv else None
            result = _run_result(Path(run), Path(log), args.warmup_steps, wall, csv_path)
            if args.peak_bf16_tflops is not None:
                from qwen_sft.assets import QWEN4_HF_REVISION

                peak = _positive(args.peak_bf16_tflops, "peak BF16 TFLOPS")
                if result[1]["settings"]["model"]["hf_revision"] == QWEN4_HF_REVISION:
                    from qwen_sft.megatron.mfu import qwen4_mfu

                    result[0]["mfu"] = qwen4_mfu(*result, peak)
                else:
                    result[0]["mfu"] = _qwen38_mfu(*result, peak)
            successful[label] = result
            report["runs"][label] = result[0]
        except (OSError, TypeError, KeyError, ValueError) as exc:
            report["runs"][label] = {"status": "FAIL", "error": str(exc)}
            report["status"] = "FAIL"
    if labels[0] in successful:
        for label in labels[1:]:
            if label not in successful:
                continue
            comparison = _compare_inputs(successful[labels[0]], successful[label])
            report["comparisons"][label] = comparison
            if not comparison["same_workload"] and report["status"] == "PASS":
                report["status"] = "NOT_COMPARABLE"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['status']} {args.out}")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
