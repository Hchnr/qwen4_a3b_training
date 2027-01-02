"""Opt-in training telemetry: step metrics, phase timings and SwanLab export.

Telemetry is disabled unless requested through the environment, so normal runs
keep their exact artifact set and overhead.  Set ``QWEN_SFT_TELEMETRY=1`` for
local JSONL metrics (``<out>/telemetry/steps.jsonl``), and configure SwanLab
with ``SWANLAB_PROJECT`` / ``SWANLAB_API_KEY`` (plus optional ``SWANLAB_MODE``,
``SWANLAB_HOST``, ``SWANLAB_WORKSPACE``, ``SWANLAB_GROUP``, ``SWANLAB_TAGS`` or
``SWANLAB_NAME``) to upload the same points.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import queue
import threading
import time
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from qwen_sft.assets import DENSE_HF_REVISIONS, QWEN4_HF_REVISION, inspect_weights, verify_model_assets

DEFAULT_PEAK_BF16_TFLOPS = 989.4


def validate_sqrt_loss_report(sample_tokens, tokens, numerator, denominator):
    """Check one pack against the supervised counts of its original dialogues."""
    counts = tuple(sample_tokens)
    if (not counts or any(type(n) is not int or n < 1 for n in counts)
            or sum(counts) != tokens
            or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0
                   for x in (numerator, denominator))
            or not math.isclose(denominator, math.fsum(map(math.sqrt, counts)), rel_tol=1e-5)):
        raise ValueError("Invalid sqrt loss report or per-dialogue supervised counts")


def sqrt_loss_metrics(loss, *, numerator, denominator, token_sum, supervised_tokens):
    """Check the native global loss after summing both columns over all DP ranks and GA slots."""
    if (not all(math.isfinite(v) and v >= 0 for v in (loss, numerator, denominator, token_sum))
            or denominator <= 0 or supervised_tokens <= 0
            or not math.isclose(loss, numerator / denominator, rel_tol=1e-5, abs_tol=1e-7)):
        raise ValueError("Global sqrt loss differs from the reduced microbatch reports")
    return {
        "train/token_loss": token_sum / supervised_tokens,
        "train/weighted_loss_sum": numerator,
        "train/loss_weight_sum": denominator,
    }


def telemetry_enabled() -> bool:
    """Return whether structured telemetry was requested for this process."""
    requested = os.environ.get("QWEN_SFT_TELEMETRY", "").strip().lower()
    if requested in {"0", "false", "off", "no"}:
        return False
    if requested in {"1", "true", "on", "yes"}:
        return True
    mode = os.environ.get("SWANLAB_MODE", "").strip().lower()
    if mode in {"disabled", "off", "none", "0", "false"}:
        return False
    return bool(mode or os.environ.get("SWANLAB_API_KEY") or os.environ.get("SWANLAB_PROJECT")
                or os.environ.get("SWANLAB_NAME"))


class PhaseRecorder:
    """Accumulate host-side phase seconds without inserting CUDA syncs."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.active = False

    def begin(self) -> None:
        self.seconds = {}
        self.calls = {}
        self.active = True

    def end(self) -> dict[str, float]:
        self.active = False
        return dict(self.seconds)

    def record(self, phase: str, elapsed: float) -> None:
        if not self.active:
            return
        self.seconds[phase] = self.seconds.get(phase, 0.0) + elapsed
        self.calls[phase] = self.calls.get(phase, 0) + 1

    @contextmanager
    def phase(self, name: str):
        if not self.active:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, time.perf_counter() - start)


def _as_mapping(value) -> dict:
    if isinstance(value, dict):
        return value
    if hasattr(value, "__dict__"):
        return vars(value)
    raise TypeError(f"Expected a mapping or settings object, got {type(value).__name__}")


def _dense_fields(model) -> tuple[Path, str, str]:
    values = _as_mapping(model)
    return Path(values["hf_path"]), values["hf_revision"], values.get("trainable", "all")


def dense_coefficients(cfg: dict, weights: dict[str, int]) -> dict[str, float]:
    """Derive useful forward/backward FLOP coefficients for dense Qwen3.5/3.8."""
    text, vision = cfg["text_config"], cfg["vision_config"]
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
    if not full_attention or not linear_attention or not all(
        sizes[name] for name in ("mlp", "linear_attn", "self_attn", "vision_patches", "vision_merger")
    ):
        raise ValueError("Unexpected dense model weights or layer types")
    return {
        "linear_per_token": (
            6 * (sizes["mlp"] + sizes["linear_attn"] + sizes["self_attn"] + weights["lm_head.weight"])
            + 21 * linear_attention * gdn_state_size
        ),
        "dense_mlp_per_token": 6 * sizes["mlp"],
        "gdn_per_token": 6 * sizes["linear_attn"] + 21 * linear_attention * gdn_state_size,
        "language_attention_per_token": 6 * sizes["self_attn"],
        "lm_head_per_token": 6 * weights["lm_head.weight"],
        "causal_per_pair": 12 * full_attention * query_channels,
        "vision_per_patch": 6 * sizes["vision_patches"],
        "vision_per_merge": 6 * sizes["vision_merger"],
        "vision_quadratic": 12 * vision["depth"] * vision["hidden_size"],
        "merge_unit": vision["spatial_merge_size"] ** 2,
        "full_attention_layers": full_attention,
        "linear_attention_layers": linear_attention,
        "query_channels": query_channels,
        "gdn_state_size": gdn_state_size,
        "mlp_params": sizes["mlp"],
        "linear_attn_params": sizes["linear_attn"],
        "self_attn_params": sizes["self_attn"],
        "lm_head_params": weights["lm_head.weight"],
        "vision_patch_params": sizes["vision_patches"],
        "vision_merger_params": sizes["vision_merger"],
        "vision_depth": vision["depth"],
        "vision_hidden_size": vision["hidden_size"],
    }


def raw_trace_counts(rows) -> dict[str, float]:
    """Additive token/sample/vision counts available for every model family."""
    rows = list(rows)
    samples = [sample for row in rows for sample in row.get("samples", [row])]
    lengths = [sample["sequence_length"] for sample in samples]
    patch_counts = [math.prod(grid) for sample in samples for grid in sample.get("grid", [])]
    nonpadding = sum(row["sequence_length"] for row in rows)
    padding = sum(row.get("padding_tokens", 0) for row in rows)
    return {
        "tokens": float(nonpadding),
        "nonpadding_tokens": float(nonpadding),
        "padding_tokens": float(padding),
        "physical_tokens": float(nonpadding + padding),
        "supervised_tokens": float(sum(row.get("supervised_tokens", 0) for row in rows)),
        "samples": float(len(samples)),
        "images": float(sum(len(sample.get("grid", [])) for sample in samples)),
        "questions": float(sum(row.get("num_questions", 1) for row in rows)),
        "sequence_length_sum": float(sum(lengths)),
        "sequence_length_count": float(len(lengths)),
        "sequence_length_min": float(min(lengths)) if lengths else 0.0,
        "sequence_length_max": float(max(lengths)) if lengths else 0.0,
        "causal_pairs": float(sum(length * (length + 1) // 2 for length in lengths)),
        "vision_patch_count": float(sum(patch_counts)),
        "vision_square_sum": float(sum(count * count for count in patch_counts)),
    }


def dense_geometry(rows, *, merge_unit: int = 1) -> dict[str, float]:
    """Extract additive token/vision geometry used by useful-MFU accounting."""
    counts = raw_trace_counts(rows)
    counts["vision_merge_tokens"] = counts["vision_patch_count"] // merge_unit
    return counts


def dense_useful_flops(coefficients: dict[str, float], rows, *, supervised_output=False) -> float:
    """Compute useful dense SFT FLOPs for trace rows using compare_performance rules."""
    geometry = dense_geometry(rows, merge_unit=coefficients["merge_unit"])
    return sum(dense_flop_breakdown(coefficients, geometry, supervised_output=supervised_output).values())


def dense_flop_breakdown(coefficients: dict[str, float], geometry: dict[str, float], *,
                         supervised_output=False) -> dict[str, float]:
    """Break useful FLOPs into the exact groups used by compare_performance."""
    tokens = geometry["tokens"]
    merge_tokens = geometry.get(
        "vision_merge_tokens", geometry["vision_patch_count"] // max(1, coefficients["merge_unit"])
    )
    return {
        "dense_mlp": coefficients["dense_mlp_per_token"] * tokens,
        "gdn": coefficients["gdn_per_token"] * tokens,
        "language_attention": (
            coefficients["language_attention_per_token"] * tokens
            + coefficients["causal_per_pair"] * geometry["causal_pairs"]
        ),
        "lm_head": coefficients["lm_head_per_token"] * (geometry["supervised_tokens"] if supervised_output else tokens),
        "vision": (
            coefficients["vision_per_patch"] * geometry["vision_patch_count"]
            + coefficients["vision_per_merge"] * merge_tokens
            + coefficients["vision_quadratic"] * geometry["vision_square_sum"]
        ),
    }


class DenseFlopCounter:
    """Load pinned dense model geometry once and count useful FLOPs per step."""

    ADDITIVE_COUNTS = (
        "tokens", "nonpadding_tokens", "padding_tokens", "physical_tokens", "supervised_tokens",
        "samples", "images", "questions", "sequence_length_sum", "sequence_length_count",
        "causal_pairs", "vision_patch_count", "vision_merge_tokens", "vision_square_sum",
    )

    def __init__(self, model, *, supervised_output=False) -> None:
        self.supervised_output = supervised_output
        hf_path, revision, trainable = _dense_fields(model)
        if revision not in DENSE_HF_REVISIONS or trainable != "all":
            raise ValueError("Dense MFU accounting requires a pinned dense Qwen3.5/Qwen3.8 full SFT model")
        verify_model_assets(hf_path, revision)
        cfg = json.loads((hf_path / "config.json").read_text(encoding="utf-8"))
        weights = {
            name: math.prod(record.shape)
            for name, record in inspect_weights(hf_path).items()
            if len(record.shape) >= 2
        }
        self.coefficients = dense_coefficients(cfg, weights)

    def __call__(self, rows) -> float:
        return dense_useful_flops(self.coefficients, rows, supervised_output=self.supervised_output)

    def counts(self, rows) -> dict[str, float]:
        geometry = dense_geometry(rows, merge_unit=self.coefficients["merge_unit"])
        return {key: float(geometry[key]) for key in self.ADDITIVE_COUNTS}

    def from_counts(self, counts: dict[str, float]) -> tuple[float, dict[str, float]]:
        geometry = {key: float(counts.get(key, 0.0)) for key in self.ADDITIVE_COUNTS}
        geometry["vision_merge_tokens"] = geometry["vision_patch_count"] // max(
            1, int(self.coefficients["merge_unit"])
        )
        breakdown = dense_flop_breakdown(self.coefficients, geometry, supervised_output=self.supervised_output)
        return sum(breakdown.values()), breakdown


class SwanLabSession:
    """Small fault-tolerant wrapper around the optional SwanLab client."""

    def __init__(self, module) -> None:
        self.module = module
        self.closed = False
        self.failed = False

    @classmethod
    def open(cls, out: Path, snapshot: dict, *, module=None) -> "SwanLabSession | None":
        mode = os.environ.get("SWANLAB_MODE", "").strip().lower()
        if mode in {"disabled", "off", "none", "0", "false"}:
            return None
        if not mode:
            mode = "online"
        api_key = os.environ.get("SWANLAB_API_KEY") or None
        host = os.environ.get("SWANLAB_HOST") or None
        if module is None:
            try:
                module = importlib.import_module("swanlab")
            except Exception as exc:  # pragma: no cover - optional dependency
                warnings.warn(f"SwanLab is not importable ({exc}); keeping local telemetry only", RuntimeWarning)
                return None
        # SwanLab 0.10 reads project/experiment fields as nested settings from
        # JSON-valued environment variables, so legacy flat SWANLAB_* names must
        # not leak into its pydantic source while we forward them as init kwargs.
        legacy_keys = (
            "SWANLAB_PROJECT", "SWANLAB_NAME", "SWANLAB_WORKSPACE", "SWANLAB_GROUP",
            "SWANLAB_TAGS", "SWANLAB_HOST", "SWANLAB_DESCRIPTION", "SWANLAB_ID", "SWANLAB_RESUME",
        )
        legacy = {key: os.environ.pop(key) for key in legacy_keys if key in os.environ}
        try:
            if api_key and mode == "online":
                try:
                    module.login(api_key=api_key, host=host)
                except TypeError:
                    module.login(api_key=api_key)
                except Exception as exc:  # pragma: no cover - network/auth failures
                    warnings.warn(f"SwanLab login failed ({exc}); continuing without upload", RuntimeWarning)
                    return None
            kwargs = {
                "mode": mode,
                "project": legacy.get("SWANLAB_PROJECT") or "qwen-sft",
                "name": legacy.get("SWANLAB_NAME") or out.name,
                "config": snapshot,
                "log_dir": str(out / "swanlab"),
            }
            for env_name, key in (
                ("SWANLAB_WORKSPACE", "workspace"),
                ("SWANLAB_GROUP", "group"),
                ("SWANLAB_DESCRIPTION", "description"),
                ("SWANLAB_ID", "id"),
            ):
                if value := legacy.get(env_name):
                    kwargs[key] = value
            if tags := legacy.get("SWANLAB_TAGS"):
                kwargs["tags"] = [tag.strip() for tag in tags.split(",") if tag.strip()]
            if resume := legacy.get("SWANLAB_RESUME"):
                kwargs["resume"] = resume
            try:
                module.init(**kwargs)
            except Exception as exc:  # pragma: no cover - network failures
                warnings.warn(f"SwanLab init failed ({exc}); continuing without upload", RuntimeWarning)
                return None
        finally:
            os.environ.update(legacy)
        return cls(module)

    def log(self, metrics: dict, step: int) -> None:
        if self.closed or self.failed:
            return
        try:
            self.module.log(dict(metrics), step=step)
        except TypeError:
            # Older or minimal SwanLab builds accept step positionally.
            self.module.log(dict(metrics), step)
        except Exception as exc:  # pragma: no cover - network failures
            warnings.warn(f"SwanLab log failed ({exc}); upload disabled", RuntimeWarning)
            self.failed = True

    def close(self, state: str = "success") -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.module.finish(state=state)
        except TypeError:
            self.module.finish()
        except Exception:  # pragma: no cover - network failures
            pass


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def step_metrics(
    *,
    loss: float,
    grad_norm: float | None,
    learning_rate: float,
    elapsed_seconds: float,
    physical_tokens: float,
    nonpadding_tokens: float,
    supervised_tokens: float,
    useful_flops: float = 0.0,
    world_size: int = 1,
    peak_bf16_tflops: float | None = None,
    memory_allocated: float | None = None,
    memory_reserved: float | None = None,
    questions: float | None = None,
    consumed_samples: float | None = None,
    geometry: dict[str, float] | None = None,
    flop_breakdown: dict[str, float] | None = None,
    mfu_coefficients: dict[str, float] | None = None,
    megatron_tflops_per_gpu: float | None = None,
    memory_current_allocated: float | None = None,
    memory_current_reserved: float | None = None,
    memory_free: float | None = None,
    memory_total: float | None = None,
    extra_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    """Build flat legacy metrics plus grouped SwanLab-friendly metrics."""
    elapsed = _finite_number(elapsed_seconds)
    if elapsed is None or elapsed <= 0:
        raise ValueError("elapsed_seconds must be finite and positive")
    geometry = {key: float(value) for key, value in (geometry or {}).items()}
    peak = peak_bf16_tflops or float(os.environ.get("QWEN_SFT_PEAK_BF16_TFLOPS", DEFAULT_PEAK_BF16_TFLOPS))
    result = {
        "elapsed_seconds": elapsed,
        "loss": loss,
        "learning_rate": learning_rate,
        "train/elapsed_seconds": elapsed,
        "train/step_ms": elapsed * 1000,
        "train/loss": loss,
        "train/learning_rate": learning_rate,
    }
    if grad_norm is not None:
        result["grad_norm"] = grad_norm
        result["train/grad_norm"] = grad_norm
    for name, count in (
        ("physical_tokens_per_second", physical_tokens),
        ("nonpadding_tokens_per_second", nonpadding_tokens),
        ("supervised_tokens_per_second", supervised_tokens),
    ):
        value = count / elapsed
        result[name] = value
        result[f"throughput/{name}"] = value
    for legacy, grouped, value in (
        ("physical_tokens", "tokens/physical", physical_tokens),
        ("nonpadding_tokens", "tokens/nonpadding", nonpadding_tokens),
        ("supervised_tokens", "tokens/supervised", supervised_tokens),
    ):
        result[legacy] = value
        result[grouped] = value
    physical = max(physical_tokens, 0.0)
    if physical > 0:
        padding = geometry.get("padding_tokens", physical - nonpadding_tokens)
        result["tokens/padding"] = padding
        result["tokens/padding_ratio"] = padding / physical
        result["tokens/padding_fraction"] = padding / physical
        result["tokens/sequence_utilization"] = nonpadding_tokens / physical
    if nonpadding_tokens > 0:
        result["tokens/supervised_ratio"] = supervised_tokens / nonpadding_tokens
    if questions is not None:
        result["questions_per_second"] = questions / elapsed
        result["throughput/questions_per_second"] = questions / elapsed
    if consumed_samples is not None:
        result["consumed_samples"] = consumed_samples
        result["train/consumed_samples"] = consumed_samples
    for key, value in (
        ("samples", "throughput/samples_per_second"),
        ("images", "throughput/images_per_second"),
        ("questions", "throughput/pack_questions_per_second"),
    ):
        if key in geometry and geometry[key] > 0:
            result[value] = geometry[key] / elapsed
    for key in (
        "samples", "images", "questions", "causal_pairs", "sequence_length_sum", "sequence_length_count",
        "vision_patch_count", "vision_merge_tokens", "vision_square_sum",
    ):
        if key in geometry:
            result[f"geometry/{key}"] = geometry[key]
    count = geometry.get("sequence_length_count", 0)
    if count > 0:
        result["geometry/sequence_length_mean"] = geometry["sequence_length_sum"] / count
    if geometry.get("samples", 0) > 0:
        result["geometry/tokens_per_sample"] = nonpadding_tokens / geometry["samples"]
        result["geometry/supervised_tokens_per_sample"] = supervised_tokens / geometry["samples"]
    if geometry.get("questions", 0) > 0:
        result["geometry/tokens_per_question"] = nonpadding_tokens / geometry["questions"]
    if geometry.get("vision_patch_count", 0) > 0:
        patches = geometry["vision_patch_count"]
        result["geometry/vision_mean_patch_area"] = geometry["vision_square_sum"] / patches
        if "vision_merge_tokens" in geometry:
            result["geometry/vision_merge_ratio"] = geometry["vision_merge_tokens"] / patches

    if useful_flops > 0:
        result["useful_tflops_per_step"] = useful_flops / 1e12
        result["mfu_percent"] = 100 * useful_flops / (peak * 1e12 * world_size * elapsed)
        result["flops/useful_total"] = useful_flops
        result["flops/useful_tflops_per_step"] = useful_flops / 1e12
        result["flops/useful_per_token"] = useful_flops / max(nonpadding_tokens, 1.0)
        result["mfu/useful_percent"] = result["mfu_percent"]
        result["mfu/useful_mfu_percent"] = result["mfu_percent"]
        result["mfu/useful_tflop_sum"] = useful_flops / 1e12
        result["mfu/useful_tflops_per_gpu"] = useful_flops / (elapsed * 1e12 * max(world_size, 1))
    if flop_breakdown:
        total = sum(flop_breakdown.values())
        for name, count in flop_breakdown.items():
            result[f"flops/{name}"] = count
            share = 100 * count / total if total > 0 else 0.0
            result[f"flops/useful_share_percent/{name}"] = share
            result[f"mfu/useful_flops_share_percent/{name}"] = share
    if mfu_coefficients:
        for name, value in mfu_coefficients.items():
            result[f"mfu/coefficient/{name}"] = value
    for key in (
        "tokens", "nonpadding_tokens", "physical_tokens", "padding_tokens", "supervised_tokens",
        "samples", "images", "questions", "causal_pairs", "vision_patch_count",
        "vision_merge_tokens", "vision_square_sum", "language_causal_pairs", "vision_noncausal_pairs",
        "projected_positions", "microbatches",
    ):
        if key in geometry:
            result[f"mfu/count/{key}"] = geometry[key]
    result["mfu/step_seconds"] = elapsed
    result["mfu/peak_bf16_tflops_per_gpu"] = peak
    result["mfu/world_size"] = world_size
    if megatron_tflops_per_gpu is not None:
        result["mfu/model_tflops_per_gpu"] = megatron_tflops_per_gpu
        result["mfu/model_percent"] = 100 * megatron_tflops_per_gpu / peak
    if memory_allocated is not None:
        result["memory_allocated_gib"] = memory_allocated
        result["memory/peak_allocated_gib"] = memory_allocated
    if memory_reserved is not None:
        result["memory_reserved_gib"] = memory_reserved
        result["memory/peak_reserved_gib"] = memory_reserved
    if memory_current_allocated is not None:
        result["memory/allocated_gib"] = memory_current_allocated
    if memory_current_reserved is not None:
        result["memory/reserved_gib"] = memory_current_reserved
    if memory_reserved is not None and memory_allocated is not None:
        result["memory/fragmentation_gib"] = memory_reserved - memory_allocated
    if memory_current_reserved is not None and memory_current_allocated is not None:
        result["memory/cache_gib"] = memory_current_reserved - memory_current_allocated
    if memory_free is not None:
        result["memory/free_gib"] = memory_free
    if memory_total is not None:
        result["memory/total_gib"] = memory_total
    if memory_total:
        result["memory/used_ratio"] = 1.0 - max(memory_free or 0.0, 0.0) / memory_total
    for key, value in (extra_metrics or {}).items():
        result[key] = value
    return {key: value for key, value in result.items() if _finite_number(value) is not None}


_WRITER_STOP = object()


class _AsyncLogWriter:
    """Single background thread for JSONL persistence and SwanLab uploads."""

    def __init__(self, local_path: Path, swanlab: "SwanLabSession | None") -> None:
        self.local_path = local_path
        self.swanlab = swanlab
        self.queue: queue.Queue = queue.Queue(maxsize=1024)
        self.thread = threading.Thread(target=self._run, name="qwen-sft-telemetry", daemon=True)
        self._stream = None
        self._failed = False
        self.thread.start()

    def submit(self, row: dict, metrics: dict, step: int) -> None:
        try:
            self.queue.put_nowait((row, metrics, step))
        except queue.Full:
            if not self._failed:
                warnings.warn("Telemetry writer queue is full; dropping metrics for this step", RuntimeWarning)
                self._failed = True

    def close(self) -> None:
        self.queue.put((_WRITER_STOP, None, None))
        self.thread.join()
        if self._stream is not None:
            self._stream.close()

    def _run(self) -> None:
        while True:
            row, metrics, step = self.queue.get()
            if row is _WRITER_STOP:
                break
            try:
                self.local_path.parent.mkdir(parents=True, exist_ok=True)
                if self._stream is None:
                    self._stream = self.local_path.open("a", encoding="utf-8")
                self._stream.write(json.dumps(row, allow_nan=False) + "\n")
                self._stream.flush()
            except Exception as exc:  # pragma: no cover - disk failures
                warnings.warn(f"Telemetry JSONL write failed ({exc})", RuntimeWarning)
            if self.swanlab is not None:
                self.swanlab.log(metrics, step)


class TrainingTelemetry:
    """Rank-zero metrics writer/uploader plus all-rank dense FLOP accounting."""

    def __init__(self, out: Path, snapshot: dict | None = None, *, model=None, rank: int = 0,
                 enabled: bool | None = None, swanlab_module=None, flop_counter=None) -> None:
        self.out = Path(out)
        self.snapshot = snapshot or {}
        self.rank = rank
        self.enabled = telemetry_enabled() if enabled is None else enabled
        self.phase = PhaseRecorder()
        self.world_size = int(self.snapshot.get("world_size", 1) or 1)
        self._swanlab = None
        self._writer = None
        self._flop_counter = flop_counter
        settings = self.snapshot.get("settings", {})
        self._qwen4_dialogue = (
            flop_counter is None
            and settings.get("model", {}).get("hf_revision") == QWEN4_HF_REVISION
            and settings.get("data", {}).get("dialogue") is not None
        )
        self._qwen4_coefficients = None
        self._pending: dict | None = None
        self._local_path = self.out / "telemetry" / "steps.jsonl"
        if not self.enabled:
            return
        if self._qwen4_dialogue and rank == 0 and model is not None:
            from qwen_sft.megatron.mfu import qwen4_coefficients

            try:
                self._qwen4_coefficients = qwen4_coefficients(self.out, self.snapshot)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                warnings.warn(f"Qwen4 dialogue MFU unavailable ({exc})", RuntimeWarning)
        if model is not None and self._flop_counter is None:
            try:
                values = _as_mapping(model)
                dense_model = (values.get("hf_revision") in DENSE_HF_REVISIONS
                               and values.get("trainable", "all") == "all")
            except Exception:
                dense_model = False
            if dense_model:
                try:
                    train = self.snapshot.get("settings", {}).get("train", {})
                    self._flop_counter = DenseFlopCounter(model, supervised_output=train.get("supervised_output", False))
                except Exception as exc:
                    if rank == 0:
                        warnings.warn(f"Dense MFU telemetry disabled ({exc})", RuntimeWarning)
        if rank == 0:
            self._swanlab = SwanLabSession.open(self.out, self.snapshot, module=swanlab_module)
            self._writer = _AsyncLogWriter(self._local_path, self._swanlab)

    @classmethod
    def from_env(cls, out: Path, snapshot: dict | None = None, **kwargs) -> "TrainingTelemetry":
        return cls(out, snapshot, **kwargs)

    def begin_step(self) -> None:
        if self.enabled and self.rank == 0:
            self.phase.begin()

    def end_step(self) -> dict[str, float]:
        if self.enabled and self.rank == 0:
            return self.phase.end()
        return {}

    @contextmanager
    def track(self, phase: str):
        with self.phase.phase(phase):
            yield

    def local_flops(self, rows) -> float:
        if not self.enabled or self._flop_counter is None:
            return 0.0
        return self._flop_counter(rows)

    def local_counts(self, rows) -> dict[str, float] | None:
        if not self.enabled:
            return None
        if self._flop_counter is not None:
            return self._flop_counter.counts(rows)
        rows = list(rows)
        counts = raw_trace_counts(rows)
        if self._qwen4_dialogue:
            from qwen_sft.megatron.mfu import dialogue_geometry

            # Every rank enters the same all-reduce even when a pack is missing
            # geometry. Zero valid microbatches causes rank zero to withhold MFU.
            try:
                geometry = dialogue_geometry(rows, self.snapshot)
            except (KeyError, IndexError, TypeError, ValueError):
                geometry = Counter()
            for key in ("microbatches", "language_positions", "language_causal_pairs",
                        "vision_raw_patches", "vision_noncausal_pairs", "vision_merged_tokens"):
                counts[key] = float(geometry[key])
            counts["vision_merge_tokens"] = counts["vision_merged_tokens"]
            if geometry["microbatches"]:
                counts["vision_square_sum"] = counts["vision_noncausal_pairs"]
            if self.snapshot["settings"].get("train", {}).get("supervised_output"):
                counts["projected_positions"] = float(geometry["projected_positions"])
        return counts

    def analyze_counts(self, rows) -> dict[str, float] | None:
        if not self.enabled or self._flop_counter is None:
            return None
        return self._flop_counter.counts(rows)

    def flop_breakdown(self, counts: dict[str, float] | None) -> tuple[float, dict[str, float]]:
        if not self.enabled or self._flop_counter is None or not counts:
            return 0.0, {}
        return self._flop_counter.from_counts(counts)

    @property
    def mfu_coefficients(self) -> dict[str, float] | None:
        if not self.enabled or self._flop_counter is None:
            return None
        return dict(self._flop_counter.coefficients)

    def reduce_stats(self, values: list[float], replica: int = 1) -> list[float]:
        """Sum per-rank counts across the world while counting TP/CP replicas once."""
        if not self.enabled:
            return values
        try:
            import torch
            import torch.distributed as dist
        except Exception:  # pragma: no cover - torch always exists in training
            return values
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return values
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        tensor = torch.tensor(values, dtype=torch.float64, device=device)
        dist.all_reduce(tensor)
        return (tensor.cpu() / max(1, replica)).tolist()

    def record_step(self, iteration: int, *, metrics_inputs: dict, phase_seconds: dict[str, float] | None = None) -> None:
        if not self.enabled:
            return
        self._pending = {
            "iteration": iteration,
            "inputs": dict(metrics_inputs),
            "phase_seconds": dict(phase_seconds or {}),
        }

    def flush_step(self, elapsed_seconds: float | None = None, megatron_tflops_per_gpu: float | None = None) -> None:
        pending = self._pending
        self._pending = None
        if pending is None or self.rank != 0:
            return
        inputs = dict(pending["inputs"])
        elapsed = elapsed_seconds if elapsed_seconds is not None else inputs.get("elapsed_seconds")
        inputs.pop("elapsed_seconds", None)
        if self._qwen4_dialogue:
            from qwen_sft.megatron.mfu import _component_flops

            # Never substitute the trainer's generic dense attention estimate.
            counts = inputs.get("geometry") or {}
            coefficients = self._qwen4_coefficients
            complete = (coefficients is not None
                        and counts.get("microbatches") == self.snapshot["settings"]["train"]["global_batch_size"]
                        and counts.get("language_positions") == inputs["nonpadding_tokens"]
                        and counts.get("vision_raw_patches") == counts.get("vision_patch_count")
                        and (not self.snapshot["settings"]["train"].get("supervised_output")
                             or counts.get("projected_positions") == inputs["supervised_tokens"])
                        and all(k in counts for k in ("language_causal_pairs", "vision_noncausal_pairs",
                                                     "vision_merged_tokens", "vision_raw_patches")))
            breakdown = _component_flops(coefficients, counts) if complete else {}
            inputs.update(
                useful_flops=sum(breakdown.values()), flop_breakdown=breakdown,
                mfu_coefficients=coefficients if complete else None, megatron_tflops_per_gpu=None,
                extra_metrics={**(inputs.get("extra_metrics") or {}), "mfu/incomplete": float(not complete)},
            )
        elif megatron_tflops_per_gpu is not None:
            inputs["megatron_tflops_per_gpu"] = megatron_tflops_per_gpu
        try:
            metrics = step_metrics(elapsed_seconds=elapsed, **inputs)
        except Exception as exc:
            warnings.warn(f"Telemetry step metrics skipped ({exc})", RuntimeWarning)
            return
        self.log_step(pending["iteration"], metrics, phase_seconds=pending["phase_seconds"])

    def log_step(self, iteration: int, metrics: dict, *, phase_seconds: dict[str, float] | None = None) -> None:
        if not self.enabled or self.rank != 0:
            return
        clean = {key: value for key, value in metrics.items() if _finite_number(value) is not None}
        phases = {key: value for key, value in (phase_seconds or {}).items()
                  if _finite_number(value) is not None}
        elapsed = clean.get("elapsed_seconds")
        for name, seconds in phases.items():
            clean[f"phase_{name}_seconds"] = seconds
            clean[f"phase/{name}_seconds"] = seconds
            if elapsed and elapsed > 0:
                fraction = seconds / elapsed
                clean[f"phase_{name}_fraction"] = fraction
                clean[f"phase/{name}_fraction"] = fraction
            calls = self.phase.calls.get(name)
            if calls is not None and self.phase.active is False:
                clean[f"phase/{name}_calls"] = calls
        row = {"iteration": iteration, **clean}
        if phases:
            row["phase_seconds"] = phases
        if self._writer is not None:
            self._writer.submit(row, clean, iteration)

    def close(self, state: str = "success") -> None:
        if self.rank == 0:
            try:
                self.flush_step()
            except ValueError:
                self._pending = None
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            if self._swanlab is not None:
                self._swanlab.close(state)
