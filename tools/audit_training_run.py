"""Audit completed Action58 traces without training dependencies."""

import argparse
import hashlib
import json
import math
import re
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from qwen_sft.config import SFTSettings
from qwen_sft.data.reference_packs import validate_pack_coordinates
from qwen_sft.data.schedule import SourceSchedule
from qwen_sft.sft.pack_geometry import validate_packed_segments


_TRACE = re.compile(r"dp_rank_(\d{5,})\.jsonl\Z")
_KEY = re.compile(r"[0-9a-f]{64}\Z")


def _int(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _nonnegative(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return value


def _source_schedule(data, manifest):
    # A byte-identical copy of the recipe suffices for replaying its source slots.
    contents = manifest.read_bytes()
    if hashlib.sha256(contents).hexdigest() != data["manifest_sha256"]:
        raise ValueError("manifest TOML SHA-256 differs from the training snapshot")
    entries = tomllib.loads(contents.decode())["dataloader_train"]["datasets"]
    pairs = [[entry["path"], entry["ratio"]] for entry in entries]
    digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    if digest != data["ordered_pairs_sha256"]:
        raise ValueError("ordered catalog/ratio SHA-256 differs from the training snapshot")
    ratios = [_int(ratio, "source ratio", 1) for _, ratio in pairs]
    if len(ratios) != data["expected_sources"] or sum(ratios) != data["expected_ratio_sum"]:
        raise ValueError("manifest source count or ratio total differs from the training snapshot")
    return SourceSchedule(ratios, seed=data["seed"], mode=data["mode"], fixed_sources=data.get("fixed_sources", ()))


def _validate_sample(record, rank, slot, source, text_only=False):
    if not isinstance(record, dict):
        raise ValueError("sample record must be an object")
    for field, expected in (("rank", rank), ("global_id", slot), ("source", source)):
        if _int(record[field], field) != expected:
            raise ValueError(f"{field} must be {expected}, found {record[field]}")
    if not isinstance(record["key"], str) or _KEY.fullmatch(record["key"]) is None:
        raise ValueError("missing SHA-256 window key")
    if text_only:
        if record["camera_valid"] != [] or record["grid"] != [] or any(
            _int(record[k], k) for k in ("vision_tokens", "action_rows", "action_scalars", "state_dims")
        ):
            raise ValueError("Text SFT must not contain images or action metadata")
        if _int(record["supervised_tokens"], "supervised_tokens", 1) > _int(record["sequence_length"], "sequence_length", 1):
            raise ValueError("Invalid text supervision")
    else:
        cameras = record["camera_valid"]
        if not isinstance(cameras, list) or not all(type(valid) is bool for valid in cameras) or not any(cameras):
            raise ValueError("microbatch has no verified camera observation")
        grid = record["grid"]
        if not isinstance(grid, list) or not grid or any(
            not isinstance(thw, list) or len(thw) != 3 or any(type(dim) is not int or dim <= 0 for dim in thw)
            for thw in grid
        ):
            raise ValueError("expected a nonempty positive vision grid")
        _int(record["state_dims"], "state_dims")
        rows = _int(record["action_rows"], "action_rows", 1)
        scalars = _int(record["action_scalars"], "action_scalars", 1)
        answer = _int(record["supervised_tokens"], "supervised_tokens", 1)
        vision = _int(record["vision_tokens"], "vision_tokens", 1)
        if scalars < rows or _int(record["sequence_length"], "sequence_length", 1) < answer + vision:
            raise ValueError("inconsistent action or token counts")
    skips = record["skips"]
    if (not isinstance(skips, list) or any(not isinstance(skip, dict)
            or not isinstance(skip.get("reason"), str) or not skip["reason"] for skip in skips)):
        raise ValueError("skip records require a reason")


def _validate_batch(record, rank, slot, first_sample, sources, ga, coverage, sft, text_only=False, *,
                    segment_alignment=1, sample_rank=None, vision_calls=None):
    if record.get("pair_isolation_perturbation"):
        raise ValueError("perturbed isolation diagnostics cannot pass training integrity audit")
    _validate_sample(record, rank, slot, sources[0], text_only)
    iteration = slot // ga + 1
    expected_vision = 0 if text_only else (ga if vision_calls is None else vision_calls)
    for field, expected in (("iteration", iteration), ("optimizer_step", iteration), ("vision_forwards", expected_vision)):
        if _int(record[field], field) != expected:
            raise ValueError(f"{field} must be {expected}, found {record[field]}")
    _nonnegative(record["loss"], "loss")
    _nonnegative(record["grad_norm"], "grad_norm")
    lr = _nonnegative(record["lr"], "lr")
    if coverage and lr == 0:
        raise ValueError("coverage requires a nonzero learning rate")
    samples = record.get("samples")
    pad = _int(record.get("padding_tokens", 0), "padding_tokens")
    real = record["sequence_length"]
    physical = _int(record.get("physical_sequence_length", real), "physical_sequence_length", 1)
    if physical != real + pad:
        raise ValueError("physical sequence length differs from real tokens plus padding")
    if sft.fixed_length_padding and physical != sft.sequence_length:
        raise ValueError("physical sequence length differs from the configured fixed length")
    if not sft.fixed_length_padding and pad:
        raise ValueError("padding tokens present with fixed length padding disabled")
    if real > sft.sequence_length:
        raise ValueError("real token count exceeds the configured sequence length")
    if sft.packing:
        if not isinstance(samples, list) or len(samples) != len(sources) or record["num_questions"] != len(sources):
            raise ValueError("sample count differs from the configured packing")
        for sample_slot, (sample, source) in enumerate(zip(samples, sources, strict=True), start=first_sample):
            _validate_sample(sample, rank if sample_rank is None else sample_rank, sample_slot, source, text_only)
        for field in ("sequence_length", "supervised_tokens", "vision_tokens", "action_rows", "action_scalars",
                      "state_dims"):
            if record[field] != sum(sample[field] for sample in samples):
                raise ValueError(f"packed {field} differs from the individual samples")
        if record["grid"] != [grid for sample in samples for grid in sample["grid"]]:
            raise ValueError("packed grids differ from the individual samples")
        sample_lengths = [sample["sequence_length"] for sample in samples]
        occupied = validate_packed_segments(record, sample_lengths, segment_alignment)
        if any(length > sft.max_sequence_length for length in record["segment_lengths"]):
            raise ValueError("packed segment exceeds the configured per-sample sequence length")
    elif samples is not None or record.get("num_questions", 1) != 1:
        raise ValueError("unexpected packing in a single-sample run")
    else:
        occupied = real
    if "local_loss_sum" in record or "local_loss_tokens" in record:
        if _int(record.get("local_loss_tokens"), "local_loss_tokens", 1) != record["supervised_tokens"]:
            raise ValueError("local CE denominator differs from supervised_tokens")
        _nonnegative(record.get("local_loss_sum"), "local_loss_sum")
    return (samples if samples is not None else [record]), occupied


def _read_batches(run, schedule, batches, dp_size, ga, coverage, sft, text_only=False, *, segment_alignment=1,
                  reference_dp=None, vision_calls=None):
    traces = {}
    for path in sorted((run / "trace").glob("dp_rank_*.jsonl")):
        match = _TRACE.fullmatch(path.name)
        if match is None or int(match[1]) in traces:
            raise ValueError(f"invalid or duplicate DP rank trace {path}")
        traces[int(match[1])] = path
    if set(traces) != set(range(dp_size)):
        raise ValueError(f"expected DP ranks 0 through {dp_size - 1}, found {sorted(traces)}")

    window_keys = defaultdict(set)
    samples_per_pack = sft.samples_per_microbatch
    per_rank = []
    for rank, path in sorted(traces.items()):
        records = []
        next_samples = Counter()
        last_occupied = {}
        with path.open(encoding="utf-8") as stream:
            for slot, line in enumerate(stream):
                if slot >= batches:
                    raise ValueError(f"{path}: contains more than {batches} microbatches")
                try:
                    record = json.loads(line)
                    count = samples_per_pack
                    if count is None:
                        count = _int(record["num_questions"], "num_questions", 1)
                        if count > sft.sequence_length:
                            raise ValueError("sample count exceeds the token budget")
                    sample_rank, _ = validate_pack_coordinates(record, rank, slot, dp_size, reference_dp)
                    first_sample = next_samples[sample_rank]
                    sources = [schedule.source_at(position) for position in range(first_sample, first_sample + count)]
                    samples, occupied = _validate_batch(record, rank, slot, first_sample, sources, ga, coverage,
                                                        sft, text_only, segment_alignment=segment_alignment,
                                                        sample_rank=sample_rank, vision_calls=vision_calls)
                    previous_occupied = last_occupied.get(sample_rank)
                    if samples_per_pack is None and previous_occupied is not None:
                        if previous_occupied + record["segment_lengths"][0] <= sft.sequence_length:
                            raise ValueError("first sample of this batch fits in the preceding token budget")
                    last_occupied[sample_rank] = occupied
                    for sample_slot, sample in enumerate(samples, start=first_sample):
                        key = sample["key"]
                        if key in window_keys[sample_slot]:
                            raise ValueError("duplicate window key across ranks in the same slot")
                        window_keys[sample_slot].add(key)
                    next_samples[sample_rank] += len(samples)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{path}:{slot + 1}: {exc}") from exc
                records.append(record)
        if len(records) != batches:
            raise ValueError(f"{path}: expected {batches} microbatches, found {len(records)}")
        per_rank.append(records)
    return per_rank


def _summarize(records, slots, local_ce, *, microbatches):
    samples = [sample for record in records for sample in record.get("samples", [record])]
    skips = Counter(skip["reason"] for sample in samples for skip in sample["skips"])
    answers = sum(sample["supervised_tokens"] for sample in samples)
    real = sum(sample["sequence_length"] for sample in samples)
    padding = sum(record.get("padding_tokens", 0) for record in records)
    physical = real + padding
    loss_sum = math.fsum(record["local_loss_sum"] for record in records) if local_ce else None
    return {
        "scheduled_slots": slots,
        "scheduled_microbatches": microbatches,
        "observed_candidate_attempts": len(samples) + skips.total(),
        "skipped_candidates": skips.total(),
        "skip_reasons": dict(sorted(skips.items())),
        "delivered_and_committed_questions": len(samples),
        "action_rows": sum(sample["action_rows"] for sample in samples),
        "action_scalars": sum(sample["action_scalars"] for sample in samples),
        "state_absent_questions": sum(sample["state_dims"] == 0 for sample in samples),
        "supervised_tokens": answers,
        "physical_tokens": physical,
        "nonpadding_tokens": real,
        "padding_tokens": padding,
        "vision_tokens": sum(sample["vision_tokens"] for sample in samples),
        "supervision_fraction": answers / physical if physical else None,
        "local_ce_sum": loss_sum,
        "local_ce_tokens": answers if local_ce else None,
        "answer_ce": loss_sum / answers if local_ce and answers else None,
    }


def audit_training_run(run: Path, *, manifest: Path | None = None):
    snapshot = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    settings = snapshot["settings"]
    data, train, parallel = (settings[name] for name in ("data", "train", "parallel"))
    sft = SFTSettings(**settings.get("sft", {}))
    if sft.packing:
        _int(sft.samples_per_pack, "samples_per_pack", 2)
    _int(sft.max_sequence_length, "max_sequence_length", 1)
    samples_per_pack = sft.samples_per_microbatch
    mode = data["mode"]
    world = _int(snapshot["world_size"], "world_size", 1)
    physical_ga = _int(snapshot["gradient_accumulation"], "gradient_accumulation", 1)
    dimensions = math.prod(_int(parallel[name], name, 1) for name in ("tp", "pp", "cp"))
    dp_size, remainder = divmod(world, dimensions)
    mbs = _int(train["micro_batch_size"], "micro_batch_size", 1)
    gbs = _int(train["global_batch_size"], "global_batch_size", 1)
    paired = train.get("pair_fixed_packs", False)
    if type(paired) is not bool or mbs != (2 if paired else 1) or remainder or gbs != dp_size * physical_ga * mbs:
        raise ValueError("snapshot has inconsistent ordinary DP, MBS or gradient accumulation")
    if paired and (dp_size, physical_ga, gbs, sft.sequence_length, mode, data.get("balance_fixed_packs")) != (8, 2, 32, 16128, "fixed", True):
        raise ValueError("paired audit requires the supported DP8/GA2 four-slot fixed-pack geometry")
    ga = physical_ga * mbs
    steps = _int(train["train_iters"], "train_iters", 1)
    text_only = settings.get("model", {}).get("text_only", False)
    if text_only:
        with Path(data["text_path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != data["text_sha256"]:
                raise ValueError("Text shard checksum mismatch")
        schedule = SourceSchedule([1], seed=data["seed"], mode=mode)
    else:
        schedule = _source_schedule(data, manifest if manifest is not None else Path(data["manifest_toml"]))
    if mode == "coverage" and (ga != 1 or steps != len(schedule.ratios) or samples_per_pack != 1):
        raise ValueError("coverage requires one optimizer update per source with GA=1")
    alignment = _int(data.get("pack_segment_alignment", 1), "pack_segment_alignment", 1)
    reference_dp = data.get("fixed_pack_reference_dp")
    if reference_dp is not None and (
        _int(reference_dp, "fixed_pack_reference_dp", 1) != 8 or mode != "fixed" or alignment != 4 or
        samples_per_pack is not None or dp_size * ga % reference_dp
    ):
        raise ValueError("invalid fixed pack reference topology or packing settings")
    per_rank = _read_batches(run, schedule, steps * ga, dp_size, ga, mode == "coverage", sft, text_only,
                             segment_alignment=alignment, reference_dp=reference_dp, vision_calls=physical_ga)
    slots_per_rank = [sum(row.get("num_questions", 1) for row in rows) for rows in per_rank]
    reference_counts = Counter()
    if reference_dp:
        for rows in per_rank:
            for row in rows:
                reference_counts[row["reference_dp_rank"]] += row["num_questions"]
    source_slots = max(reference_counts.values()) if reference_dp else max(slots_per_rank)
    sources = [schedule.source_at(slot) for slot in range(source_slots)]
    records = [record for rank_records in per_rank for record in rank_records]
    if len({"local_loss_sum" in record for record in records}) != 1:
        raise ValueError("rank-local CE fields are present for only part of the run")
    local_ce = "local_loss_sum" in records[0]
    grouped = [[] for _ in schedule.ratios]
    by_step = [[] for _ in range(steps)]
    for record in records:
        for sample in record.get("samples", [record]):
            grouped[sample["source"]].append(sample)
        by_step[record["iteration"] - 1].append(record)
    ce_gaps = []
    for step, microbatches in enumerate(by_step, start=1):
        if len({(row["loss"], row["lr"]) for row in microbatches}) != 1:
            raise ValueError(f"iteration {step} has inconsistent step loss or learning rate")
        if local_ce:
            ce_sum = math.fsum(row["local_loss_sum"] for row in microbatches)
            tokens = sum(row["local_loss_tokens"] for row in microbatches)
            ce_gaps.append(abs(ce_sum / tokens - microbatches[0]["loss"]))
    counts = Counter(sources)
    report = {
        "status": "PASS",
        "scope": "Committed microbatch traces and candidate outcomes recorded on those microbatches",
        "mode": mode,
        "manifest_toml_sha256": data["manifest_sha256"],
        "ordered_pairs_sha256": data["ordered_pairs_sha256"],
        "optimizer_updates": steps,
        "ordinary_dp_size": dp_size,
        "gradient_accumulation": physical_ga,
        "logical_pack_slots_per_rank": ga,
        "packs_per_model_call": mbs,
        "observed_sources": sorted(counts),
        "source_by_slot": sources,
        "rank_local_ce_available": local_ce,
        "samples_per_microbatch": samples_per_pack,
        "max_reconstructed_step_ce_abs_error": max(ce_gaps, default=None),
        "totals": _summarize(records, len(sources), local_ce, microbatches=steps * ga * dp_size),
        "per_source": {str(source): _summarize(rows, counts[source], local_ce and samples_per_pack == 1,
                                              microbatches=counts[source] * dp_size if samples_per_pack == 1 else None)
                       for source, rows in enumerate(grouped)},
    }
    if text_only:
        del report["manifest_toml_sha256"], report["ordered_pairs_sha256"]
        report["text_sha256"] = data["text_sha256"]
    if reference_dp:
        report["sample_slots_per_reference_rank"] = [reference_counts[i] for i in range(reference_dp)]
    if samples_per_pack is None:
        report["pack_token_budget"] = sft.sequence_length
        report["sample_slots_per_rank"] = slots_per_rank
    if mode == "coverage":
        fields = ("rank", "key", "grid", "camera_valid", "media_delta_s", "state_dims", "supervised_tokens",
                  "action_rows", "action_scalars", "vision_forwards", "lr", "loss", "local_loss_sum",
                  "local_loss_tokens", "grad_norm", "parameter_probes")
        matrix = []
        for slot, source in enumerate(sources):
            rank_records = [rank[slot] for rank in per_rank]
            evidence = [{field: record[field] for field in fields if field in record} for record in rank_records]
            matrix.append({"source": source, "global_id": slot, "ranks": evidence})
        report["coverage_matrix"] = matrix
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run directory containing run_config.json and trace/")
    parser.add_argument("--out", type=Path, required=True, help="path to the audit JSON report")
    parser.add_argument("--manifest", type=Path, help="byte-identical copy of the training recipe TOML")
    args = parser.parse_args()
    try:
        report = audit_training_run(args.run, manifest=args.manifest)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        report = {"status": "FAIL", "error": str(exc)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['status']} {args.out}")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
