#!/usr/bin/env python3
"""Audit a pinned local Qwen snapshot and optionally verify a Bridge HF export."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from qwen_sft.assets import (
    compare_export,
    inspect_weights,
    model_revision,
    model_spec,
    sha256_file,
    verify_model_assets,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hash-shards", action="store_true", help="Read and hash all weight bytes")
    parser.add_argument("--compare-export", type=Path)
    args = parser.parse_args()
    revision = model_revision(args.hf)
    hashes = verify_model_assets(args.hf, revision)
    records = inspect_weights(args.hf)
    shards = sorted({record.shard for record in records.values()})
    mtp_keys = sorted(name for name in records if name.startswith("mtp."))
    skipped = [] if model_spec(revision).key == "qwen38_flash_next" else mtp_keys
    if (len(records), len(shards), len(mtp_keys)) != model_spec(revision).inventory:
        raise ValueError("Unexpected snapshot tensor or shard counts")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "weight_map.json").open("w") as stream:
        json.dump({
            "revision": revision, "tensor_count": len(records), "shard_count": len(shards),
            "tensor_bytes": sum(record.size for record in records.values()),
            "expected_mapped": len(records) - len(skipped), "mtp_keys": mtp_keys, "skipped_mtp": skipped,
            "shard_hashes_requested": args.hash_shards,
            "tensors": {name: asdict(record) for name, record in sorted(records.items())},
        }, stream, indent=2)
    with (args.out / "assets.sha256").open("w") as stream:
        for name, digest in sorted(hashes.items()):
            stream.write(f"{digest}  {name}\n")
        if args.hash_shards:
            for shard in shards:
                stream.write(f"{sha256_file(args.hf / shard)}  {shard}\n")
                stream.flush()
    if args.hash_shards:
        (args.out / "shard_hashes_complete.json").write_text(json.dumps({"shard_count": len(shards)}) + "\n")
    print(f"Header inventory: {len(records)} tensors, {len(shards)} shards, "
          f"{len(mtp_keys)} MTP entries, {len(skipped)} skipped")
    if args.compare_export is not None:
        report = compare_export(args.hf, args.compare_export, include_mtp=model_spec(revision).key == "qwen38_flash_next")
        (args.out / "roundtrip.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"HF export tensor comparison: {report['status']} ({report['matched']}/{report['expected']})")
        return int(report["status"] != "PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
