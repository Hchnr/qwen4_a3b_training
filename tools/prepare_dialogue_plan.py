"""Pin and prepare external dialogue packing without starting a training job."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
from io import BytesIO
from itertools import accumulate
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np

from qwen_sft.config import load_run_settings
from qwen_sft.data.dialogue_catalog import build_vqa_manifest, read_pinned_json


_ACTION_REFERENCES = {
    "dd8e83c418e00fa90f17ae29d619d6c7bb635a1022ab3fb6424f4006412ff1c5":
        "566bd85a51bb3bc703c67e3ad0b40b96858b8f04aa103ec90cac2a3129fa7765",
    "cfd0ef372d5257941642ce00863b64e2980231df6c163d168f22bc7a7ce500bd":
        "00b5dd3a2acfcdb797b118539c1bed1bfb1256d827fa387f6dfc48479ba1dc6a",
}
_ACTION_TEMPLATE = "cbad793417178000a8145de58db885ecf45a8f8380393dbbf24373b52f046ddc"
_VQA_REVIEWS = {
    "a34d32fbad39d208ea54f6fd13d74fc6b65e7f638952f09dc47fbbc6ab7af0d6":
        ("44d1b60dfaadda033a0d35016664d15e294b2e30f6323269adf3bb07a869910c", 141),
    "527598319c0a664caeac68856e75285bfa7ebdb193367f59b1aa54fef9809c82":
        ("c72b1e240f924c9d4433620f7ebfabdbd4e30a2df06c2fb971d27f66494678ae", 55),
}
_AUDIO_TOKENS = (
    "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>",
    "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>",
)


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


def _read_part(path, start, stop, identity, rejected):
    with np.load(path, allow_pickle=False) as part:
        index_meta = json.loads(part["metadata"].item())
        if index_meta != {"identity": identity, "start": start, "stop": stop}:
            raise ValueError(f"Wrong data or range in length index {path.name}")
        lengths, images = part["lengths"], part["has_image"]
        if (lengths.dtype != np.int32 or images.dtype != np.bool_ or
                lengths.shape != (stop - start,) or images.shape != lengths.shape or np.any(lengths < 0)
                or not np.array_equal(np.flatnonzero(lengths == 0), rejected) or images[rejected].any()):
            raise ValueError(f"Invalid length index {path.name}")
        return lengths, images


def _read_vqa_review(inputs, path):
    if path is None:
        return {}
    if not inputs.settings.model.is_qwen38:
        raise ValueError("The pinned VQA reviews apply to the Qwen3.8 tokenizer; scan Qwen4 lengths afresh")
    raw = path.read_bytes()
    pinned = _VQA_REVIEWS.get(inputs.catalogs[1].digest)
    if pinned is None or hashlib.sha256(raw).hexdigest() != pinned[0]:
        raise ValueError("VQA isolation review must match the pinned release and reviewed exclusions")
    review = json.loads(raw)
    excluded = {int(row): record["id"] for row, record in review.items() if record["excluded"] is not None}
    if len(excluded) != pinned[1]:
        raise ValueError("Unexpected number of excluded VQA dialogues in the pinned review")
    return excluded


def _range_exclusions(review, source, start, stop):
    rows = sorted(row - start for row in review if start <= row < stop) if source == 1 else []
    return np.asarray(rows, dtype=np.int64)


def _measure_rows(inputs, source, start, stop, excluded):
    from qwen_sft.data.dialogue_qwen4 import DialogueTooLong

    lengths = np.zeros(stop - start, dtype=np.int32)
    has_image = np.zeros(stop - start, dtype=np.bool_)
    for local, row in enumerate(range(start, stop)):
        try:
            if source == 1 and row in excluded:
                if inputs.catalogs[source][row]["id"] != excluded[row]:
                    raise ValueError("VQA exclusion row ID differs from the audited review")
                continue
            length = inputs.measure(source, row)
            if not (0 < length.physical <= inputs.settings.sft.max_sequence_length and length.answer > 0):
                raise ValueError("Invalid measured length or supervision")
        except DialogueTooLong as exc:
            # Keep the measured length. The planner requires a separate decision
            # before leaving any over-budget dialogue out of the training mix.
            lengths[local] = exc.length
            continue
        except Exception as exc:
            raise ValueError(f"Dialogue length scan failed at source {source}, row {row}: {exc}") from exc
        lengths[local] = length.physical
        has_image[local] = length.image > 0
    return lengths, has_image


def _initialize_measure(inputs, excluded):
    global _MEASURE_CONTEXT
    _MEASURE_CONTEXT = inputs, excluded


def _measure_part(part):
    source, start, stop = part
    inputs, excluded = _MEASURE_CONTEXT
    return _measure_rows(inputs, source, start, stop, excluded)


def _measure_range(inputs, source, start, stop, excluded, workers):
    if workers == 1:
        return _measure_rows(inputs, source, start, stop, excluded)
    bounds = [start + (stop - start) * i // workers for i in range(workers + 1)]
    split = ((source, first, last) for first, last in zip(bounds, bounds[1:]))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork"),
        initializer=_initialize_measure, initargs=(inputs, excluded),
    ) as pool:
        parts = list(pool.map(_measure_part, split))
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def _measure_action_reference(inputs, start, stop, release_tokenizer):
    """Use the exact published Action lengths after validating row order and tokenizer compatibility."""
    if not inputs.settings.model.is_qwen38:
        raise ValueError("The published Action lengths require the audited Qwen3.8 tokenizer; index Qwen4 afresh")
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from qwen_sft.assets import PINNED_MODEL_HASHES
    from qwen_sft.data.dialogue_catalog import _shard_path

    catalog = inputs.catalogs[0]
    expected_length_sha256 = _ACTION_REFERENCES.get(catalog.digest)
    if expected_length_sha256 is None or inputs.identity["template_sha256"] != _ACTION_TEMPLATE:
        raise ValueError("The Action length reference applies only to an audited release and template")
    manifest, _ = read_pinned_json(catalog.root / "manifest.json", catalog.digest)
    old_raw = release_tokenizer.read_bytes()
    model = inputs.settings.model
    current_raw = (Path(model.hf_path) / "tokenizer.json").read_bytes()
    if (hashlib.sha256(old_raw).hexdigest() != manifest["tokenizer_sha256"]
            or hashlib.sha256(current_raw).hexdigest() != PINNED_MODEL_HASHES[model.hf_revision]["tokenizer.json"]):
        raise ValueError("Unexpected release or training tokenizer")
    old, current = json.loads(old_raw), json.loads(current_raw)
    old_tokens, current_tokens = old.pop("added_tokens"), current.pop("added_tokens")
    extra = current_tokens[len(old_tokens):]
    if (old != current or current_tokens[:len(old_tokens)] != old_tokens
            or tuple(token["content"] for token in extra) != _AUDIO_TOKENS
            or any(token["normalized"] for token in extra)):
        raise ValueError("Training tokenizer differs beyond the audited literal Audio and TTS tokens")
    ref = (catalog.root / "reference/action.npy").read_bytes()
    if hashlib.sha256(ref).hexdigest() != expected_length_sha256:
        raise ValueError("Action length reference checksum differs from the pinned release")
    reference = np.load(BytesIO(ref), allow_pickle=False)
    if (reference.dtype != np.int32 or reference.shape != (len(catalog), 3)
            or np.any(reference[:, 1:] < 1)):
        raise ValueError("Invalid published Action reference layout")
    lengths = reference[start:stop, 0] - 1
    if np.any(lengths <= 0) or np.any(lengths > inputs.settings.sft.max_sequence_length):
        raise ValueError("Published Action dialogue exceeds the configured maximum")

    # The release stores one trailing, unsupervised separator. Native SFT shifts
    # by one token. Every published Action dialogue contains anchor frame(s).
    anchors = set(map(int, np.linspace(start, stop - 1, num=min(32, stop - start), dtype=np.int64)))
    offset = 0
    verified = 0
    next_progress = 50000
    for shard in catalog.shards:
        end = offset + shard.rows
        first, last = max(start, offset), min(stop, end)
        if first < last:
            raw = _shard_path(catalog.root, shard.path).read_bytes()
            if len(raw) != shard.size or hashlib.sha256(raw).hexdigest() != shard.sha256:
                raise ValueError(f"Action shard differs from its release manifest: {shard.path}")
            with pq.ParquetFile(pa.BufferReader(raw)) as parquet:
                if parquet.metadata.num_rows != shard.rows:
                    raise ValueError(f"Action shard row count differs: {shard.path}")
                table = parquet.read(columns=["data", "provenance"], use_threads=False)
            table = table.slice(first - offset, last - first)
            stats = pc.extract_regex(
                table["provenance"], r'"tokens":(?P<tokens>[0-9]+),"loss_tokens":(?P<loss>[0-9]+)',
            )
            for field, column in (("tokens", 0), ("loss", 1)):
                values = pc.cast(pc.struct_field(stats, field), pa.int32())
                if values.null_count or not np.array_equal(values.to_numpy(), reference[first:last, column]):
                    raise ValueError(f"Action provenance and published length disagree: {shard.path}")
            # All new literals contain "audio_" or "tts_". Neither the pinned
            # template nor its Action content joins (camera labels, image tags
            # and role delimiters) can synthesize either marker across fields.
            flags = pc.match_substring_regex(table["data"], r"audio_|tts_|\\u")
            if flags.null_count:
                raise ValueError(f"Missing Action dialogue payload: {shard.path}")
            check = set(np.flatnonzero(flags.to_numpy())) | {
                row - first for row in anchors if first <= row < last
            }
            for relative in sorted(check):
                row_id = first + int(relative)
                item = table["data"][int(relative)].as_py()
                length = inputs._encoder().measure(
                    {"id": str(row_id), "type": "understanding", "data": item},
                    media_root=catalog.root, expected_source="action",
                )
                if not (length.physical == reference[row_id, 0] - 1
                        and length.answer == reference[row_id, 1] and length.image > 0):
                    raise ValueError(f"Training encoder differs from published Action length at row {row_id}")
            verified += last - first
            if verified >= next_progress:
                print(f"Action release index {start}:{stop}: {verified} verified", file=sys.stderr, flush=True)
                next_progress += 50000
        offset = end
        if end >= stop:
            break
    if verified != stop - start:
        raise ValueError("Action shard ranges do not cover the requested index")
    return lengths, np.ones_like(lengths, dtype=np.bool_)


def index(inputs, root, shard, shards, only_source=None, action_release_tokenizer=None, review=None, workers=1):
    root.mkdir(parents=True, exist_ok=True)
    summary = []
    excluded = _read_vqa_review(inputs, review)
    for source, catalog in enumerate(inputs.catalogs):
        if only_source is not None and only_source != source:
            continue
        path, start, stop = _part(root, len(catalog), source, shard, shards)
        rejected = _range_exclusions(excluded, source, start, stop)
        if path.exists():
            lengths, _ = _read_part(path, start, stop, inputs.identity, rejected)
        else:
            if source == 0 and action_release_tokenizer is not None:
                lengths, has_image = _measure_action_reference(inputs, start, stop, action_release_tokenizer)
            else:
                lengths, has_image = _measure_range(inputs, source, start, stop, excluded, workers)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            try:
                with tmp.open("xb") as stream:
                    np.savez(stream, lengths=lengths, has_image=has_image, metadata=json.dumps(
                        {"identity": inputs.identity, "start": start, "stop": stop}, sort_keys=True,
                    ))
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    previous_lengths, previous_images = _read_part(path, start, stop, inputs.identity, rejected)
                    if not (np.array_equal(lengths, previous_lengths) and np.array_equal(has_image, previous_images)):
                        raise ValueError("Duplicate length indexes disagree")
            finally:
                tmp.unlink(missing_ok=True)
        report = {"source": source, "first": start, "rows": stop - start, "excluded": len(rejected)}
        if inputs.settings.model.is_qwen4:
            report["overlength"] = int(np.count_nonzero(lengths > inputs.settings.sft.max_sequence_length))
        summary.append(report)
    return {"shard": shard, "shards": shards, "sources": summary}


def build(inputs, index_root, shards, out, world_size, epochs, cycles, review=None, *, exclude_overlength=False):
    from qwen_sft.data.bfd import write_bfd_plan
    from qwen_sft.data.dialogue_training import DIALOGUE_RATIOS

    lengths, images, excluded_rows, overlength_counts = [], [], [], []
    excluded = _read_vqa_review(inputs, review)
    settings = inputs.settings
    if exclude_overlength and not settings.model.is_qwen4:
        raise ValueError("Measured overlength exclusions apply only to freshly indexed Qwen4 dialogue")
    cap = settings.sft.max_sequence_length
    for source, catalog in enumerate(inputs.catalogs):
        columns = [
            _read_part(path, start, stop, inputs.identity, _range_exclusions(excluded, source, start, stop))
            for path, start, stop in (_part(index_root, len(catalog), source, i, shards) for i in range(shards))
        ]
        source_lengths = np.concatenate([column[0] for column in columns])
        source_images = np.concatenate([column[1] for column in columns])
        overlength = source_lengths > cap
        if overlength.any() and not exclude_overlength:
            raise ValueError(f"{int(overlength.sum())} dialogues at source {source} exceed the {cap} token "
                             "limit; review the length index and explicitly select --exclude-overlength")
        overlength_counts.append(int(overlength.sum()))
        source_lengths[overlength] = 0
        source_images[overlength] = False
        excluded_rows.append(np.flatnonzero(source_lengths == 0).tolist())
        lengths.append(source_lengths)
        images.append(source_images)
    dp = settings.ordinary_dp_size(world_size)
    digest = write_bfd_plan(
        out, lengths=lengths, image_flags=images, ratios=DIALOGUE_RATIOS,
        identity=inputs.identity, dp_size=dp, accumulation=settings.gradient_accumulation(dp),
        budget=settings.sft.sequence_length, segment_alignment=settings.data.pack_segment_alignment,
        seed=settings.data.seed, epochs=epochs, cycles=cycles, require_vision=True,
        excluded_rows=excluded_rows if any(excluded_rows) else None,
    )
    plan = json.loads((out / "plan.json").read_text())
    return {
        "plan": str(out.resolve()), "plan_sha256": digest, "updates": plan["updates"],
        "epoch_boundaries": list(accumulate(plan["epochs"])),
        "dp": dp, "cycles": cycles, "counts_per_epoch": plan["counts_per_epoch"],
        "overlength_exclusions": overlength_counts,
    }


def write_training_config(template, settings, result, output):
    dialogue = replace(settings.data.dialogue, plan=result["plan"], plan_sha256=result["plan_sha256"])
    # Qwen4 decays across the complete packed plan. Keep the Qwen3.8 recipe's
    # first-epoch horizon when the template doesn't specify an explicit one.
    horizon = result["updates"] if settings.model.is_qwen4 else result["epoch_boundaries"][0]
    train = replace(
        settings.train, train_iters=result["updates"],
        lr_decay_iters=settings.train.lr_decay_iters or horizon,
    )
    replace(settings, data=replace(settings.data, dialogue=dialogue), train=train).validate()
    data_table = "\n".join(f"{key} = {json.dumps(value)}" for key, value in asdict(dialogue).items())
    text = (f"include = [{json.dumps(str(template.resolve(strict=True)))}]\n\n"
            f"[data.dialogue]\n{data_table}\n\n"
            f"[train]\ntrain_iters = {train.train_iters}\nlr_decay_iters = {train.lr_decay_iters}\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return str(output.resolve())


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
    scan.add_argument("--source", type=int, choices=(0, 1))
    scan.add_argument("--action-release-tokenizer", type=Path,
                      help="Reuse an audited Action length reference with its original tokenizer.json")
    scan.add_argument("--vqa-exclusions", type=Path, help="Pinned review of unreadable or over-budget VQA rows")
    scan.add_argument("--workers", type=int, default=1)
    plan = commands.add_parser("build")
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--index", required=True, type=Path)
    plan.add_argument("--out", required=True, type=Path)
    plan.add_argument("--shards", type=int, default=1)
    plan.add_argument("--world-size", type=int, required=True)
    plan.add_argument("--epochs", type=int, default=3, help="Number of independently packed epochs (default: 3)")
    plan.add_argument("--cycles", type=int)
    plan.add_argument("--vqa-exclusions", type=Path)
    plan.add_argument("--exclude-overlength", action="store_true",
                      help="For Qwen4, explicitly exclude measured over-budget rows without truncating them")
    plan.add_argument("--write-config", type=Path,
                      help="Write the plan SHA, total steps and LR horizon (full plan for Qwen4, first epoch for Qwen3.8)")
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
                if args.workers < 1:
                    parser.error("workers must be positive")
                result = index(inputs, args.out, args.shard, args.shards, args.source,
                               args.action_release_tokenizer, args.vqa_exclusions, args.workers)
            elif args.command == "build":
                if args.shards < 1:
                    parser.error("shards must be positive")
                result = build(inputs, args.index, args.shards, args.out, args.world_size,
                               args.epochs, args.cycles, args.vqa_exclusions,
                               exclude_overlength=args.exclude_overlength)
                if args.write_config is not None:
                    result["config"] = write_training_config(args.config, settings, result, args.write_config)
            else:
                dp = settings.ordinary_dp_size(args.world_size)
                verified = open_training_plan(settings, inputs, dp)
                result = {"plan_sha256": verified.sha256, "updates": verified.updates, "ordinary_dp": dp,
                          "epoch_boundaries": list(accumulate(verified.meta["epochs"]))}
        finally:
            inputs.close()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
