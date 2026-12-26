#!/usr/bin/env python3
"""Scan deterministic source samples with a pinned Qwen encoder."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import platform
import re
import sys

import numpy as np

from qwen_sft.assets import MODEL_SPECS, model_revision
from qwen_sft.data.catalogs import load_manifest
from qwen_sft.data.windows import Drop, WindowReader
from qwen_sft.sft.action_text import (
    ActionChunk,
    CHAT_END_ID,
    FORMAT,
    encode_actions,
    enumerate_chunks,
    merge_chunks,
    parse_actions,
)
from qwen_sft.sft.conversation import QwenSFTEncoder

_METRICS = ("prompt", "image", "state", "body_structure", "body_values", "answer", "physical")
_PERCENTILES = (50, 90, 95, 99)
_NUMBER = re.compile(r"-?[0-9]+")
_DEFAULT_CACHE_DIR = "/share-mixed/project/eai_pwm/cache/action128_episode_metadata_v1"


def _sample_indices(episode_spans, count, seed):
    if count == 1:
        return (0,)
    last_start, last_count = map(int, episode_spans[-1])
    total = last_start + last_count
    if count >= total:
        return range(total)
    rng = np.random.default_rng(seed)
    episodes = rng.choice(len(episode_spans), size=min(len(episode_spans), count * 2), replace=False)
    selected = {0: None}
    # Rotate across first, interior, and tail windows of independently sampled
    # trajectories. Fill missing positions with globally sampled indices.
    for offset, episode_index in enumerate(episodes):
        start, size = map(int, episode_spans[int(episode_index)])
        inner = (0, size // 2, size - 1)[offset % 3]
        selected[start + inner] = None
        if len(selected) == count:
            return selected
    while len(selected) < count:
        selected[int(rng.integers(total))] = None
    return selected


def _body_token_counts(encoder, body):
    """Count BPE tokens by overlap with the signed action-value byte spans."""
    tokenizer = encoder.tokenizer
    if tokenizer.is_fast:
        offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    else:
        offset = 0
        offsets = []
        for token_id in encoder.tokenize_text(body):
            end = offset + len(tokenizer.model.decode_single_token_bytes(token_id))
            offsets.append((offset, end))
            offset = end
        if offset != len(body.encode("ascii")):
            raise ValueError("action-token byte count differs from its canonical text")
    value_pattern = re.compile(r"^\d+@\d+ ([^\n]+)", re.MULTILINE)
    spans = (
        number.span()
        for row in value_pattern.finditer(body)
        for number in _NUMBER.finditer(body, *row.span(1))
    )
    span = next(spans, None)
    values = 0
    for offset, end in offsets:
        while span is not None and span[1] <= offset:
            span = next(spans, None)
        if span is not None and offset < span[1] and end > span[0]:
            values += 1
    return len(offsets) - values, values


def _length_summary(hist, metric):
    if not hist:
        return {f"{metric}_{part}": "" for part in (*[f"p{p}" for p in _PERCENTILES], "max")}
    total = sum(hist.values())
    sorted_bins = sorted(hist.items())
    result = {}
    bins = iter(sorted_bins)
    value, running = next(bins)
    for quantile in _PERCENTILES:
        while running < total * quantile / 100:
            value, count = next(bins)
            running += count
        result[f"{metric}_p{quantile}"] = value
    result[f"{metric}_max"] = sorted_bins[-1][0]
    return result


def _hash(array, dtype):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes()).hexdigest()


def _check_roundtrip(chunks, window, transform):
    decoded = merge_chunks(
        *(
            parse_actions(
                chunk.body,
                end_token_id=CHAT_END_ID,
                padded_rows=len(window.actions),
                row_start=chunk.row_start,
                row_end=chunk.row_end,
            )
            for chunk in chunks
        )
    )
    values, mask, times = decoded.densify(len(window.actions))
    good_rows = window.loss_mask.any(axis=1)
    if not np.array_equal(window.loss_mask, mask):
        raise ValueError("real-window roundtrip changes supervised locations")
    abs_error = np.abs(values - window.actions)
    value_error = float(abs_error[mask].max())
    time_error_us = float(np.abs(times[good_rows] - window.time_s[good_rows]).max() * 1e6)
    if value_error > 0.0005001 or time_error_us > 0.50001:
        raise ValueError("real-window roundtrip exceeds numeric or timestamp tolerance")
    normalized_dims = np.asarray(transform["normalization_mask"], dtype=bool)
    scale = np.where(normalized_dims, np.asarray(transform["scale"], dtype=np.float64), 1.0)
    inverse_dims = np.flatnonzero((scale != 0) & mask.any(axis=0))
    physical_error_by_dim = {
        str(dimension): float(abs_error[mask[:, dimension], dimension].max() / abs(scale[dimension]))
        for dimension in inverse_dims
    }
    clipped = 0
    if transform.get("clip_policy") != "none":
        # A value can reach a boundary without actual clipping. The published
        # post-transform values let us measure saturation, not clipping history.
        saturated = (window.actions == transform["clip_min"]) | (window.actions == transform["clip_max"])
        clipped = int((saturated & mask & normalized_dims).sum())
    return value_error, time_error_us, physical_error_by_dim, clipped


def _scan(reader, sources, encoder, args):
    all_summaries = []
    weighted = defaultdict(lambda: defaultdict(Counter))
    traces = []
    vision = []
    failures = []
    for spec in sources:
        histograms = defaultdict(lambda: defaultdict(Counter))
        source_weighted = defaultdict(lambda: defaultdict(Counter))
        counters = defaultdict(Counter)
        longest = {}
        indices = _sample_indices(reader.compact_episode_spans(spec), args.windows_per_source, args.seed + spec.position)
        dropped = Counter()
        completed = missing_states = 0
        for window_index in indices:
            try:
                window = reader.fetch(
                    spec.position, window_index, 0,
                    media_policy="causal_first" if args.real_images else "none",
                )
                if isinstance(window, Drop):
                    dropped[window.reason] += 1
                    failures.append({
                        "source": spec.position,
                        "sample_index": window_index,
                        "key": window.key.digest(),
                        "drop_reason": window.reason,
                    })
                    continue
                key = window.key.digest()
                selected = {
                    str(width): enumerate_chunks(window.actions, window.loss_mask, window.time_s, rows_per_chunk=width)
                    for width in args.chunk_rows
                }
                if args.include_whole:
                    selected["all"] = (ActionChunk(encode_actions(window.actions, window.loss_mask, window.time_s)),)
                worst_value_error, worst_time_error = 0.0, 0.0
                transform = reader.registry.domains[window.domain].action
                for chunks in selected.values():
                    value_error, time_error, physical_error, saturated = _check_roundtrip(chunks, window, transform)
                    worst_value_error = max(worst_value_error, value_error)
                    worst_time_error = max(worst_time_error, time_error)

                image_tokens = args.vision_token_budget
                visual_trace = None
                if args.real_images:
                    representative = next(iter(selected.values()))[0]
                    encoded = encoder.encode(window, representative, enforce_budget=False)
                    image_tokens = encoded.lengths.image
                    visual_trace = {
                        "source": spec.position,
                        "key": key,
                        "grid": encoded.image_grid_thw.tolist(),
                        "resized_hw": encoded.resized_hw,
                        "input_ids_sha256": _hash(encoded.input_ids, "<i4"),
                        "labels_sha256": _hash(encoded.targets, "<i4"),
                        "pixels_sha256": _hash(encoded.pixel_values, "<f4"),
                        "lengths": asdict(encoded.lengths),
                    }

                profiles = {}
                for label, chunks in selected.items():
                    profiles[label] = []
                    for chunk in chunks:
                        prompt_tokenized, answer, state = encoder.unexpanded_lengths(window, chunk)
                        prompt = prompt_tokenized + image_tokens - 1
                        structure, numbers = _body_token_counts(encoder, chunk.body)
                        if structure + numbers + 1 != answer:
                            raise ValueError("action segmentation differs from the native answer length")
                        lengths = {
                            "prompt": prompt,
                            "image": image_tokens,
                            "state": state,
                            "body_structure": structure,
                            "body_values": numbers,
                            "answer": answer,
                            "physical": prompt + answer,
                        }
                        profiles[label].append((chunk.request, lengths))
                temporal_rows = int(window.temporal.sum())
                missing_state = window.state is None or not window.state_mask.any()
                trace = {
                    "source": spec.position,
                    "key": key,
                    "domain": window.domain,
                    "state_dimensions": 0 if window.state_mask is None else int(window.state_mask.sum()),
                    "supervised_values": int(window.loss_mask.sum()),
                    "control_values": int((window.loss_mask & window.control_mask).sum()),
                    "max_roundtrip_abs_error": worst_value_error,
                    "max_roundtrip_time_error_us": worst_time_error,
                    "max_inverse_quantization_error_by_dimension": physical_error,
                    "saturated_values": saturated,
                }
            except (OSError, ValueError, RuntimeError) as error:
                # Keep the per-source failure evidence without storing raw captions
                # or private per-episode paths from a backend exception.
                failures.append({"source": spec.position, "sample_index": window_index, "error": type(error).__name__})
                print(f"source {spec.position} sample {window_index}: {type(error).__name__}", file=sys.stderr)
                continue

            completed += 1
            missing_states += missing_state
            traces.append(trace)
            if visual_trace is not None:
                vision.append(visual_trace)
            for label, chunks in profiles.items():
                if label != "all":
                    width = int(label)
                    counters[label]["empty_segments"] += (temporal_rows + width - 1) // width - len(chunks)
                for request, lengths in chunks:
                    for name, value in lengths.items():
                        histograms[label][name][value] += 1
                        source_weighted[label][name][value] += 1 / len(chunks)
                    counters[label]["questions"] += 1
                    counters[label]["prompt_overflow"] += lengths["prompt"] + args.reserved_answer_tokens > args.max_sequence_length
                    counters[label]["answer_overflow"] += lengths["answer"] > args.reserved_answer_tokens
                    counters[label]["sequence_overflow"] += lengths["physical"] > args.max_sequence_length
                    previous = longest.get(label)
                    if previous is None or lengths["physical"] > previous["physical"]:
                        longest[label] = lengths | {"longest_key": key, "longest_rows": request}

        for label in [str(width) for width in args.chunk_rows] + (["all"] if args.include_whole else []):
            metadata = {
                "source": spec.position,
                "ratio": spec.ratio,
                "rows": label,
                "sampled_windows": len(indices),
                "completed_windows": completed,
                "missing_states": missing_states,
                "drop_reasons": json.dumps(dropped, sort_keys=True),
                "questions": counters[label]["questions"],
                "empty_segments": counters[label]["empty_segments"],
                "prompt_overflow": counters[label]["prompt_overflow"],
                "answer_overflow": counters[label]["answer_overflow"],
                "sequence_overflow": counters[label]["sequence_overflow"],
                "longest_key": longest.get(label, {}).get("longest_key", ""),
                "longest_rows": longest.get(label, {}).get("longest_rows", ""),
            }
            for name in _METRICS:
                metadata.update(_length_summary(histograms[label][name], name))
                if completed:
                    for value, mass in source_weighted[label][name].items():
                        weighted[label][name][value] += spec.ratio * mass / completed
            all_summaries.append(metadata)
        print(f"source {spec.position}: {completed}/{len(indices)} windows", flush=True)
    return all_summaries, {label: dict(metrics) for label, metrics in weighted.items()}, traces, vision, failures


def _worker(sources, selected, args):
    import torch

    torch.set_num_threads(args.cpu_threads_per_worker)
    encoder = QwenSFTEncoder.from_pretrained(
        args.hf,
        vision_token_budget=args.vision_token_budget,
        reserved_answer_tokens=args.reserved_answer_tokens,
        max_sequence_length=args.max_sequence_length,
    )
    with WindowReader(sources, cache_dir=args.cache_dir) as reader:
        return _scan(reader, selected, encoder, args)


def _run_workers(sources, selected, args):
    if args.workers == 1:
        yield _worker(sources, selected, args)
        return
    count = min(args.workers, len(selected))
    slices = [selected[offset::count] for offset in range(count)]
    # Give each process its own image processor and media handles. Spawning
    # keeps Torch and decoder thread pools independent.
    with ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(_worker, sources, source_slice, args) for source_slice in slices]
        for job in jobs:
            yield job.result()


def _write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toml", type=Path, required=True)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows-per-source", type=int, default=16)
    parser.add_argument("--chunk-rows", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--include-whole", action="store_true")
    parser.add_argument("--real-images", action="store_true")
    parser.add_argument("--vision-token-budget", type=int, default=256)
    parser.add_argument("--reserved-answer-tokens", type=int, default=896)
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--sources", nargs="+", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cpu-threads-per-worker", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=Path(_DEFAULT_CACHE_DIR))
    args = parser.parse_args()
    if args.windows_per_source <= 0 or not all(row > 0 for row in args.chunk_rows):
        parser.error("window and chunk counts must be positive")
    if args.workers <= 0 or args.cpu_threads_per_worker <= 0:
        parser.error("worker and thread counts must be positive")
    if len(set(args.chunk_rows)) != len(args.chunk_rows):
        parser.error("--chunk-rows values must be unique")

    sources = load_manifest(args.toml)
    requested = set(args.sources) if args.sources is not None else {source.position for source in sources}
    selected_sources = [source for source in sources if source.position in requested]
    if len(selected_sources) != len(requested):
        parser.error("one or more source positions are missing")
    args.out.mkdir(parents=True, exist_ok=True)
    source_summaries, traces, vision, failures = [], [], [], []
    weighted = defaultdict(lambda: defaultdict(Counter))
    for summaries, counts, roundtrip, parity, errors in _run_workers(sources, selected_sources, args):
        source_summaries.extend(summaries)
        traces.extend(roundtrip)
        vision.extend(parity)
        failures.extend(errors)
        for label, metrics in counts.items():
            for name, histogram in metrics.items():
                weighted[label][name].update(histogram)
    _write_csv(args.out / "length_by_source.csv", sorted(source_summaries, key=lambda row: row["source"]))
    weighted_summaries = []
    for label, metrics in weighted.items():
        row = {"rows": label}
        for name in _METRICS:
            row.update(_length_summary(metrics[name], name))
        weighted_summaries.append(row)
    _write_csv(args.out / "length_weighted.csv", weighted_summaries)
    model_info = MODEL_SPECS.get(model_revision(args.hf))
    protocol = {
        "format": FORMAT,
        "numeric_scale": 1000,
        "vision_token_budget": args.vision_token_budget,
        "real_images": args.real_images,
        "chat_template": (
            model_info.chat_template if model_info and model_info.chat_template else "native Qwen4 Python"
        ),
        "python": platform.python_version(),
        "transformers": version("transformers"),
        "torch": version("torch"),
        "torchvision": version("torchvision"),
        "reasoning_effort": "off",
        "max_sequence_length": args.max_sequence_length,
        "reserved_answer_tokens": args.reserved_answer_tokens,
        "sample_seed": args.seed,
        "windows_per_source_limit": args.windows_per_source,
        "chunk_rows": args.chunk_rows,
        "termination_id": CHAT_END_ID,
        "ordered_catalog_digest": sources[0].manifest_digest,
        "candidate_chunk_rows": 2,
        "sampled_source_positions": [source.position for source in selected_sources],
        "sample_method": "first window plus seeded first/interior/tail episode sampling",
    }
    for name, data in {
        "protocol": protocol, "text_roundtrip": traces, "vision_parity": vision, "failed_windows": failures
    }.items():
        if isinstance(data, list):
            data.sort(key=lambda row: row["source"])
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    # K=2 is the default candidate. Other chunk sizes and complete windows are
    # exploratory, so their overflows remain evidence rather than a gate.
    candidates = [row for row in source_summaries if row["rows"] == "2"]
    overflow = {
        name: sum(row[name] for row in candidates)
        for name in ("prompt_overflow", "answer_overflow", "sequence_overflow")
    }
    incomplete = any(row["completed_windows"] != row["sampled_windows"] for row in source_summaries)
    failed = bool(failures or incomplete or any(overflow.values()))
    qualification = {
        "status": "FAIL" if failed else "PASS" if args.real_images and candidates else "NOT_RUN",
        "source_count": len(selected_sources),
        "completed_windows": len(traces),
        "incomplete_samples": incomplete,
        "default_candidate_overflow": overflow,
    }
    (args.out / "qualification.json").write_text(json.dumps(qualification, indent=2) + "\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
