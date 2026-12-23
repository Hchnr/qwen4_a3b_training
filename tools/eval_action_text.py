"""Run greedy Action128 evaluation against real 58src training-diagnostic cases."""

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import pyarrow.compute as pc

from qwen_sft.config import load_run_settings
from qwen_sft.data.catalogs import build_registry, load_manifest
from qwen_sft.data.windows import Drop, WindowReader
from qwen_sft.evaluation.generate import HFGenerator
from qwen_sft.evaluation.metrics import score_answer, summarize_answers, summarize_latencies
from qwen_sft.sft.action_text import ActionChunk, encode_actions
from qwen_sft.sft.conversation import QwenSFTEncoder


@dataclass(frozen=True)
class Case:
    source_position: int
    episode_index: int
    window_index: int
    row_start: int
    row_end: int


def read_cases(path: Path, *, sources: int, chunk_rows: int) -> list[Case]:
    cases = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"case line {line_number} must be an object")
            try:
                case = Case(**record)
            except TypeError as exc:
                raise ValueError(f"case line {line_number} must contain {', '.join(Case.__annotations__)}") from exc
            if any(type(value) is not int or value < 0 for value in record.values()):
                raise ValueError(f"case line {line_number} fields must be nonnegative integers")
            if case.source_position >= sources or not 0 <= case.row_end - case.row_start < chunk_rows:
                raise ValueError(f"case line {line_number} is outside the manifest or requested row budget")
            if case in seen:
                raise ValueError(f"duplicate case at line {line_number}")
            cases.append(case)
            seen.add(case)
    if not cases:
        raise ValueError("evaluation cases are empty")
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Case JSONL fields are source_position, episode_index, window_index, row_start and row_end (inclusive). "
            "For HF model placement, install the evaluation extra with pip install -e '.[text,evaluation]'."
        ),
    )
    parser.add_argument("--hf", type=Path, help="local HF weight export or official baseline")
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/run/debug8.toml"))
    parser.add_argument("--generation", choices=["greedy"], default="greedy")
    parser.add_argument("--device-map", default="auto", help="Accelerate device map, for example auto, cuda:0 or cpu")
    parser.add_argument("--prepare-only", action="store_true", help="verify and encode real prompts without loading weights")
    args = parser.parse_args()
    if args.hf is None and not args.prepare_only:
        parser.error("--hf is required for generation")
    if not args.prepare_only and find_spec("accelerate") is None:
        parser.error("HF model placement requires Accelerate. Install with pip install -e '.[text,evaluation]'.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    settings = load_run_settings(args.config)
    data, sft = settings.data, settings.sft
    model_assets = Path(settings.model.hf_path)
    cases = read_cases(args.cases, sources=data.expected_sources, chunk_rows=sft.chunk_rows)
    sources = load_manifest(
        data.manifest_toml, expected_count=data.expected_sources, expected_ratio_sum=data.expected_ratio_sum,
        expected_toml_sha256=data.manifest_sha256, expected_manifest_sha256=data.ordered_pairs_sha256,
    )
    registry = build_registry(sources)
    encoder = QwenSFTEncoder.from_pretrained(
        model_assets, revision=settings.model.hf_revision, vision_token_budget=sft.vision_token_budget,
        reserved_answer_tokens=sft.reserved_answer_tokens, max_sequence_length=sft.max_sequence_length,
    )
    generator = None
    if not args.prepare_only:
        generator = HFGenerator.from_pretrained(
            args.hf, reference=model_assets, processor=encoder.processor, device_map=args.device_map,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    scored = []
    per_source = defaultdict(list)
    first_token_times = []
    total_times = []
    with (
        (args.out / "generation_cases.jsonl").open("w", encoding="utf-8") as stream,
        WindowReader(sources, registry=registry, cache_dir=data.episode_cache) as reader,
    ):
        for case in cases:
            spec = sources[case.source_position]
            episodes = reader.episodes(spec)
            matches = pc.indices_nonzero(pc.equal(episodes["episode_index"], case.episode_index))
            if len(matches) != 1:
                raise ValueError(f"case episode is missing or ambiguous in source {case.source_position}")
            episode = episodes.slice(matches[0].as_py(), 1).to_pylist()[0]
            window = reader.read_window(spec, episode, case.window_index, media_policy=data.camera_policy)
            if isinstance(window, Drop):
                raise ValueError(f"case {window.key.digest()} in source {case.source_position}: {window.reason}")
            requested = ActionChunk("", case.row_start, case.row_end, numeric_scale=sft.numeric_scale)
            prompt = encoder.encode_prompt(window, requested)
            if case.row_end >= len(window.actions):
                raise ValueError("requested row exceeds the published window")
            reference = ActionChunk(encode_actions(
                window.actions, window.loss_mask, window.time_s,
                row_start=case.row_start, row_end=case.row_end, numeric_scale=sft.numeric_scale,
            ), case.row_start, case.row_end, numeric_scale=sft.numeric_scale)
            record = {
                "key": window.key.digest(), "source": case.source_position, "domain": window.domain,
                "rows": requested.request, "prompt_tokens": len(prompt.input_ids), "vision_tokens": prompt.image_tokens,
                "grid": prompt.image_grid_thw.tolist(), "answer_token_budget": sft.reserved_answer_tokens,
            }
            if generator is not None:
                generated = generator.generate(prompt, answer_tokens=sft.reserved_answer_tokens)
                domain = registry.domains[window.domain]
                metrics = score_answer(
                    reference, generated.body, end_token_id=generated.end_token_id,
                    truth_actions=window.actions, transform=domain.action,
                )
                score = (window.domain, metrics)
                scored.append(score)
                per_source[case.source_position].append(score)
                if generated.first_token_s is not None:
                    first_token_times.append(generated.first_token_s)
                total_times.append(generated.total_s)
                record.update({
                    "generated_tokens": generated.tokens, "finish_reason": generated.finish_reason,
                    "first_token_seconds": generated.first_token_s, "generation_seconds": generated.total_s,
                    **metrics.report(),
                })
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()

    summary = {
        "dataset": "training_diagnostic",
        "operation": "prepare_only" if args.prepare_only else "greedy_generation",
        "manifest_toml_sha256": data.manifest_sha256,
        "ordered_pairs_sha256": sources[0].manifest_digest,
        "config_sha256": settings.fingerprint,
        "hf_revision": settings.model.hf_revision,
        "requests": len(cases),
        "chunk_rows": sft.chunk_rows,
        "answer_token_budget": sft.reserved_answer_tokens,
    }
    if generator is not None:
        summary.update({
            "model_variant": "official_baseline" if args.hf.resolve() == model_assets.resolve() else "hf_export",
            "metrics": summarize_answers(scored),
            "per_source": {str(source): summarize_answers(entries) for source, entries in sorted(per_source.items())},
            "latencies": summarize_latencies(first_token_times, total_times),
        })
    (args.out / "generation_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
