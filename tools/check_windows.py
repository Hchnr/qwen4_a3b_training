"""Decode real 58-source windows and record verified media clocks and parity evidence."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from qwen4_train.data.catalogs import load_manifest
from qwen4_train.data.windows import Drop, WindowReader


def _array_hash(array):
    return None if array is None else hashlib.sha256(array.tobytes(order="C")).hexdigest()


def numeric_snapshot(window):
    return {
        "shape": list(window.actions.shape),
        "rows": int(window.temporal.sum()),
        "action_scalars": int(window.loss_mask.sum()),
        "controlled_scalars": int(window.control_mask.sum()),
        "state_dims": int(window.state_mask.sum()) if window.state_mask is not None else 0,
        "normalization_domain_id": window.norm_id,
        "domain": window.domain,
        "hz": window.hz,
        "state_dt": window.state_dt,
        "hashes": {
            name: _array_hash(getattr(window, name)) for name in (
                "actions", "dim_mask", "control_mask", "time_s", "temporal", "valid", "loss_mask", "state", "state_mask",
            )
        },
        "command_sha256": hashlib.sha256(window.command.encode()).hexdigest(),
    }


def _same_frame(causal, legacy):
    if causal.get("actual_pts") is not None and legacy.get("actual_pts") is not None:
        return causal["actual_pts"] == legacy["actual_pts"]
    if causal.get("actual_frame_index") is not None and legacy.get("actual_frame_index") is not None:
        return causal["actual_frame_index"] == legacy["actual_frame_index"]
    return False


def _pixels(causal, legacy):
    comparisons = []
    height, width = causal.image.shape[-2:]
    boxes = []
    for role, position, w, h in causal.layout:
        x0 = width - w if position == "bottom_right" else 0
        y0 = height - h if position.startswith("bottom") else 0
        boxes.append((role, x0, y0, x0 + w, y0 + h))
    for i, (role, x0, y0, x1, y1) in enumerate(boxes):
        first, second = causal.loader_meta["views"][i], legacy.loader_meta["views"][i]
        comparable = first["verified"] and second["verified"] and _same_frame(first, second)
        error = None
        if comparable:
            observed = causal.image[:, y0:y1, x0:x1].astype(np.int16)
            previous = legacy.image[:, y0:y1, x0:x1].astype(np.int16)
            error = int(np.abs(observed - previous).max())
        comparisons.append({"role": role, "same_frame": comparable, "max_abs_pixel_error": error})
    return comparisons


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toml", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all-sources", action="store_true")
    selection.add_argument("--sources", type=int, nargs="+")
    parser.add_argument("--media-policy", choices=("causal_first", "legacy_first", "none"), default="causal_first")
    parser.add_argument("--compare-legacy", action="store_true", help="Decode the original full window and compare first pixels")
    parser.add_argument("--legacy-summary", type=Path, help="Independently produced numeric baseline JSONL")
    parser.add_argument("--windows-per-source", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--indexed-jpeg", action="store_true", help="Start with the first indexed JPEG episode")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.windows_per_source <= args.max_candidates:
        parser.error("require 1 <= windows-per-source <= max-candidates")
    if args.compare_legacy and args.media_policy == "none":
        parser.error("--compare-legacy requires media")
    baseline = {}
    if args.legacy_summary:
        baseline = {item["window"]: item["numeric"] for item in map(json.loads, args.legacy_summary.read_text().splitlines())}
    args.out.mkdir(parents=True, exist_ok=True)
    sources = load_manifest(args.toml)
    positions = list(range(len(sources))) if args.all_sources else list(dict.fromkeys(args.sources))
    if any(not 0 <= p < len(sources) for p in positions):
        parser.error("source position outside manifest")
    drops, failed, backends = Counter(), {}, Counter()
    total_success = 0
    with (
        WindowReader(sources, cache_dir=args.cache_dir) as reader,
        (args.out / "window_parity.jsonl").open("w") as report,
        (args.out / "media_clock.jsonl").open("w") as clocks,
    ):
        for position in positions:
            successes = 0
            spec = sources[position]
            try:
                first_episode = reader.metadata(spec).counts[0]
                candidates = list(range(min(first_episode, args.max_candidates)))
                candidates.extend(range(int(first_episode), min(int(first_episode) + args.max_candidates, reader.window_count(spec))))
                if args.indexed_jpeg:
                    start, stop, _ = reader.first_storage_episode(spec, "indexed_jpeg_tar_v1")
                    candidates = range(start, min(stop, start + args.max_candidates))
                for index in candidates[:args.max_candidates]:
                    window = reader.fetch(position, index, 0, media_policy=args.media_policy)
                    record = {"source_position": position, "index": index, "window": window.key.digest()}
                    if isinstance(window, Drop):
                        drops[window.reason] += 1
                        record["drop"] = window.reason
                        if window.details.get("views"):
                            print(json.dumps({**record, "views": window.details["views"]}), file=clocks, flush=True)
                    else:
                        numeric = numeric_snapshot(window)
                        record.update(numeric=numeric, pixels_sha256=_array_hash(window.image))
                        views = window.loader_meta.get("views", [])
                        if views:
                            backends.update(view["backend"] for view in views if view["verified"])
                        print(json.dumps({**record, "views": views}), file=clocks, flush=True)
                        match = baseline.get(record["window"])
                        if match is not None:
                            record["legacy_numeric_match"] = numeric == match
                            if numeric != match:
                                failed[position] = "numeric parity mismatch"
                        if args.compare_legacy:
                            legacy = reader.fetch(position, index, 0, media_policy="legacy_first")
                            if isinstance(legacy, Drop):
                                record["legacy_drop"] = legacy.reason
                            else:
                                record["legacy_pixels"] = _pixels(window, legacy)
                                record["legacy_views"] = legacy.loader_meta.get("views", [])
                                if any(c["max_abs_pixel_error"] for c in record["legacy_pixels"]):
                                    failed[position] = "same-frame pixel parity mismatch"
                        successes += 1
                    print(json.dumps(record), file=report, flush=True)
                    if successes >= args.windows_per_source:
                        break
            except (OSError, ValueError, KeyError) as error:
                failed[position] = f"{type(error).__name__}: {error}"
            if successes < args.windows_per_source:
                failed.setdefault(position, f"{successes}/{args.windows_per_source} requested windows verified")
            total_success += successes
            print(f"source {position:02d} {spec.dataset}: {successes}/{args.windows_per_source}", flush=True)
    summary = {"sources": len(positions), "successful_windows": total_success, "backends": backends, "failed_sources": failed}
    (args.out / "drop_reasons.json").write_text(json.dumps(drops, indent=2))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
