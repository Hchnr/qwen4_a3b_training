"""Validate the 58-source manifest and resolve publications on this node."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import socket

from qwen4_train.data._cosmos.media_timeline import episode_views
from qwen4_train.data.catalogs import ALIAS_ROOT, CANONICAL_ROOT, POLICIES, build_registry, load_manifest, resolve_path
from qwen4_train.data.media import backend
from qwen4_train.data.windows import Drop, WindowReader


def _json_line(stream, entry):
    stream.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    stream.flush()


def _mounts():
    checks = []
    for partition in ("project", "projset"):
        old, new = (root / partition / "eai_pwm" for root in (ALIAS_ROOT, CANONICAL_ROOT))
        both = old.exists() and new.exists()
        checks.append({
            "published": str(old), "canonical": str(new), "published_exists": old.exists(),
            "canonical_exists": new.exists(), "same_file": old.samefile(new) if both else None,
        })
    return checks


def _check_files(spec, episode):
    views = []
    for view in episode_views(episode):
        kind = backend(view)
        media = resolve_path(spec.root, view["path"])
        try:
            if kind == "zarr" and media.is_dir():
                next(media.iterdir())
            else:
                with media.open("rb") as handle:
                    if not handle.read(1):
                        raise OSError("empty media file")
        except OSError as error:
            views.append({"role": view["role"], "backend": kind, "path": str(media), "error": str(error)})
        else:
            views.append({"role": view["role"], "backend": kind, "path": str(media)})
    return views


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-all-roots", action="store_true", help="Open actual episode data, command and all cameras")
    parser.add_argument("--cache-dir", default=None, help="Read or build the published metadata cache; empty disables")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    mounts = _mounts()
    (args.out / "mount_report.json").write_text(json.dumps({"node": socket.gethostname(), "mounts": mounts}, indent=2))
    sources = load_manifest(args.toml)
    registry = build_registry(sources)
    (args.out / "registry.json").write_text(json.dumps({
        "spec_hash": registry.spec_hash, "domains": [asdict(d) for d in registry.domains.values()],
        "source_specs": registry.source_specs,
    }, indent=2))
    errors, no_block = [], {}
    with (
        WindowReader(sources, registry, args.cache_dir) as reader,
        (args.out / "sources.jsonl").open("w") as source_report,
        (args.out / "cache_report.jsonl").open("w") as cache_report,
    ):
        for spec in sources:
            entry = {
                "position": spec.position, "source": spec.identity, "ratio": spec.ratio,
                "catalog": spec.catalog_path, "published_root": str(spec.published_root), "io_root": str(spec.root),
                "schema": spec.source_schema_version, "original_use_state": spec.original_use_state, "use_state": True,
                "policy": [POLICIES.get(p, p) for p in registry.policies[spec.position]],
            }
            try:
                meta = reader.metadata(spec)
                fps = meta.episodes["fps"].to_numpy()
                episode_count = len(meta.episodes)
                entry.update(
                    episodes=episode_count, windows=int(meta.ends[-1]),
                    fps=[float(fps.min()), float(fps.max())], summary=meta.summary,
                    blocks_per_stream_min={dp: episode_count // dp for dp in (8, 32, 192)},
                )
                for dp in (8, 32, 192):
                    if episode_count < dp:
                        no_block.setdefault(dp, []).append(spec.position)
                _json_line(cache_report, {
                    "position": spec.position, "cache_hit": meta.cache_hit,
                    "cache": str(meta.cache_path) if meta.cache_path else None,
                    "episodes": episode_count, "windows": int(meta.ends[-1]),
                    "first_episode": meta.episodes["episode_index"][0].as_py(),
                    "last_episode": meta.episodes["episode_index"][-1].as_py(),
                    "metadata_sha256": hashlib.sha256(json.dumps(meta.metadata).encode()).hexdigest(),
                })
                if args.check_all_roots:
                    episode = meta.episodes.slice(0, 1).to_pylist()[0]
                    entry["probe_media"] = _check_files(spec, episode)
                    data = reader.fetch(spec.position, 0, 0, media_policy="none")
                    entry["probe_numeric"] = data.reason if isinstance(data, Drop) else "PASS"
                    if "indexed_jpeg_tar_v1" in meta.summary["storages"]:
                        first_window, _, jpeg_episode = reader.first_storage_episode(spec, "indexed_jpeg_tar_v1")
                        entry["probe_media"].extend(
                            view for view in _check_files(spec, jpeg_episode)
                            if view["backend"] == "indexed_jpeg_tar_v1"
                        )
                        entry["indexed_jpeg_first_window"] = first_window
                    if any("error" in view for view in entry["probe_media"]):
                        errors.append(spec.position)
            except (OSError, ValueError, KeyError) as error:
                entry["error"] = f"{type(error).__name__}: {error}"
                errors.append(spec.position)
            _json_line(source_report, entry)

    summary = {
        "sources": len(sources), "ratio_sum": sum(spec.ratio for spec in sources),
        "ego_ratio_sum": sum(spec.ratio for spec in sources[52:]),
        "schemas": dict(Counter(spec.source_schema_version for spec in sources)),
        "state_overrides": sum(not spec.original_use_state for spec in sources),
        "domains": len(registry.domains),
        "manifest_sha256": sources[0].manifest_digest, "spec_hash": registry.spec_hash,
        "alias_remaps": sum(spec.root != spec.published_root for spec in sources),
        "empty_stream_sources": no_block, "failed_sources": errors,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, ensure_ascii=False))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
