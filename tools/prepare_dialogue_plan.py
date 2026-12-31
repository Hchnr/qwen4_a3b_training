"""Pin and prepare external dialogue packing without starting a training job."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from qwen_sft.config import load_run_settings
from qwen_sft.data.dialogue_catalog import build_vqa_manifest


def write_catalog(root, out):
    document = build_vqa_manifest(root)
    raw = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        stream.write(raw)
    return {
        "catalog": str(out.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
        "files": len(document["files"]), "rows": sum(item["rows"] for item in document["files"]),
    }


def _part(root, count, source, shard, shards):
    return root / f"source-{source}-{shard:05}-of-{shards:05}.npz", count * shard // shards, count * (shard + 1) // shards


def _read_part(path, start, stop, identity):
    with np.load(path, allow_pickle=False) as part:
        index_meta = json.loads(part["metadata"].item())
        if index_meta != {"identity": identity, "start": start, "stop": stop}:
            raise ValueError(f"Wrong data or range in length index {path.name}")
        lengths, images = part["lengths"], part["has_image"]
        if (lengths.dtype != np.int32 or images.dtype != np.bool_ or
                lengths.shape != (stop - start,) or images.shape != lengths.shape or np.any(lengths <= 0)):
            raise ValueError(f"Invalid length index {path.name}")
        return lengths, images


def index(inputs, root, shard, shards):
    root.mkdir(parents=True, exist_ok=True)
    summary = []
    for source, catalog in enumerate(inputs.catalogs):
        path, start, stop = _part(root, len(catalog), source, shard, shards)
        if path.exists():
            _read_part(path, start, stop, inputs.identity)
        else:
            lengths = np.empty(stop - start, dtype=np.int32)
            has_image = np.empty(stop - start, dtype=np.bool_)
            for local, row in enumerate(range(start, stop)):
                try:
                    length = inputs.measure(source, row)
                    if not (0 < length.physical <= inputs.settings.sft.max_sequence_length and length.answer > 0):
                        raise ValueError("Invalid measured length or supervision")
                except Exception as exc:
                    raise ValueError(f"Dialogue length scan failed at source {source}, row {row}") from exc
                lengths[local] = length.physical
                has_image[local] = length.image > 0
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            try:
                with tmp.open("xb") as stream:
                    np.savez(stream, lengths=lengths, has_image=has_image, metadata=json.dumps(
                        {"identity": inputs.identity, "start": start, "stop": stop}, sort_keys=True,
                    ))
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    previous_lengths, previous_images = _read_part(path, start, stop, inputs.identity)
                    if not (np.array_equal(lengths, previous_lengths) and np.array_equal(has_image, previous_images)):
                        raise ValueError("Duplicate length indexes disagree")
            finally:
                tmp.unlink(missing_ok=True)
        summary.append({"source": source, "first": start, "rows": stop - start})
    return {"shard": shard, "shards": shards, "sources": summary}


def build(inputs, index_root, shards, out, world_size, epochs, cycles):
    from qwen_sft.data.bfd import write_bfd_plan
    from qwen_sft.data.dialogue_training import DIALOGUE_RATIOS

    lengths, images = [], []
    for source, catalog in enumerate(inputs.catalogs):
        columns = [
            _read_part(path, start, stop, inputs.identity)
            for path, start, stop in (_part(index_root, len(catalog), source, i, shards) for i in range(shards))
        ]
        lengths.append(np.concatenate([column[0] for column in columns]))
        images.append(np.concatenate([column[1] for column in columns]))
    settings = inputs.settings
    dp = settings.ordinary_dp_size(world_size)
    digest = write_bfd_plan(
        out, lengths=lengths, image_flags=images, ratios=DIALOGUE_RATIOS,
        identity=inputs.identity, dp_size=dp, accumulation=settings.gradient_accumulation(dp),
        budget=settings.sft.sequence_length, segment_alignment=settings.data.pack_segment_alignment,
        seed=settings.data.seed, epochs=epochs, cycles=cycles, require_vision=True,
    )
    plan = json.loads((out / "plan.json").read_text())
    return {
        "plan": str(out.resolve()), "plan_sha256": digest, "updates": plan["updates"],
        "dp": dp, "cycles": cycles, "counts_per_epoch": plan["counts_per_epoch"],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("catalog-vqa")
    catalog.add_argument("--root", required=True, type=Path)
    catalog.add_argument("--out", required=True, type=Path)
    scan = commands.add_parser("index")
    scan.add_argument("--config", required=True, type=Path)
    scan.add_argument("--out", required=True, type=Path)
    scan.add_argument("--shard", type=int, default=0)
    scan.add_argument("--shards", type=int, default=1)
    plan = commands.add_parser("build")
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--index", required=True, type=Path)
    plan.add_argument("--out", required=True, type=Path)
    plan.add_argument("--shards", type=int, default=1)
    plan.add_argument("--world-size", type=int, required=True)
    plan.add_argument("--epochs", type=int, default=3)
    plan.add_argument("--cycles", type=int)
    check = commands.add_parser("check")
    check.add_argument("--config", required=True, type=Path)
    check.add_argument("--world-size", type=int, required=True)
    args = parser.parse_args()
    if args.command == "catalog-vqa":
        result = write_catalog(args.root, args.out)
    else:
        from qwen_sft.data.dialogue_training import DialogueInputs, open_training_plan

        settings = load_run_settings(args.config)
        inputs = DialogueInputs(settings)
        try:
            if args.command == "index":
                if not 0 <= args.shard < args.shards:
                    parser.error("expected 0 <= shard < shards")
                result = index(inputs, args.out, args.shard, args.shards)
            elif args.command == "build":
                if args.shards < 1:
                    parser.error("shards must be positive")
                result = build(inputs, args.index, args.shards, args.out, args.world_size, args.epochs, args.cycles)
            else:
                dp = settings.ordinary_dp_size(args.world_size)
                verified = open_training_plan(settings, inputs, dp)
                result = {"plan_sha256": verified.sha256, "updates": verified.updates, "ordinary_dp": dp}
        finally:
            inputs.close()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
