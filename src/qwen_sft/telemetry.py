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
import time
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from qwen_sft.assets import DENSE_HF_REVISIONS, inspect_weights, verify_model_assets

DEFAULT_PEAK_BF16_TFLOPS = 989.4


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
        "causal_per_pair": 12 * full_attention * query_channels,
        "vision_per_patch": 6 * sizes["vision_patches"],
        "vision_per_merge": 6 * sizes["vision_merger"],
        "vision_quadratic": 12 * vision["depth"] * vision["hidden_size"],
        "merge_unit": vision["spatial_merge_size"] ** 2,
    }


def dense_useful_flops(coefficients: dict[str, float], rows) -> float:
    """Compute useful dense SFT FLOPs for trace rows using compare_performance rules."""
    rows = list(rows)
    tokens = sum(row["sequence_length"] for row in rows)
    samples = [sample for row in rows for sample in row.get("samples", [row])]
    causal_pairs = sum(sample["sequence_length"] * (sample["sequence_length"] + 1) // 2 for sample in samples)
    patch_counts = [math.prod(grid) for sample in samples for grid in sample["grid"]]
    merge_tokens = sum(patch_counts) // coefficients["merge_unit"]
    return (
        coefficients["linear_per_token"] * tokens
        + coefficients["causal_per_pair"] * causal_pairs
        + coefficients["vision_per_patch"] * sum(patch_counts)
        + coefficients["vision_per_merge"] * merge_tokens
        + coefficients["vision_quadratic"] * sum(count * count for count in patch_counts)
    )


class DenseFlopCounter:
    """Load pinned dense model geometry once and count useful FLOPs per step."""

    def __init__(self, model) -> None:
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
        return dense_useful_flops(self.coefficients, rows)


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
) -> dict[str, float]:
    """Build flat scalar metrics shared by local JSONL and SwanLab."""
    elapsed = _finite_number(elapsed_seconds)
    if elapsed is None or elapsed <= 0:
        raise ValueError("elapsed_seconds must be finite and positive")
    result = {
        "elapsed_seconds": elapsed,
        "loss": loss,
        "learning_rate": learning_rate,
    }
    if grad_norm is not None:
        result["grad_norm"] = grad_norm
    for name, count in (
        ("physical_tokens_per_second", physical_tokens),
        ("nonpadding_tokens_per_second", nonpadding_tokens),
        ("supervised_tokens_per_second", supervised_tokens),
    ):
        result[name] = count / elapsed
    result["physical_tokens"] = physical_tokens
    result["nonpadding_tokens"] = nonpadding_tokens
    result["supervised_tokens"] = supervised_tokens
    if questions is not None:
        result["questions_per_second"] = questions / elapsed
    if consumed_samples is not None:
        result["consumed_samples"] = consumed_samples
    if useful_flops > 0:
        peak = peak_bf16_tflops or float(os.environ.get("QWEN_SFT_PEAK_BF16_TFLOPS", DEFAULT_PEAK_BF16_TFLOPS))
        result["useful_tflops_per_step"] = useful_flops / 1e12
        result["mfu_percent"] = 100 * useful_flops / (peak * 1e12 * world_size * elapsed)
    if memory_allocated is not None:
        result["memory_allocated_gib"] = memory_allocated
    if memory_reserved is not None:
        result["memory_reserved_gib"] = memory_reserved
    return {key: value for key, value in result.items() if _finite_number(value) is not None}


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
        self._flop_counter = flop_counter
        self._pending: dict | None = None
        self._local_path = self.out / "telemetry" / "steps.jsonl"
        if not self.enabled:
            return
        if model is not None and self._flop_counter is None:
            try:
                self._flop_counter = DenseFlopCounter(model)
            except Exception as exc:
                if rank == 0:
                    warnings.warn(f"Dense MFU telemetry disabled ({exc})", RuntimeWarning)
        if rank == 0:
            self._swanlab = SwanLabSession.open(self.out, self.snapshot, module=swanlab_module)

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

    def flush_step(self, elapsed_seconds: float | None = None) -> None:
        pending = self._pending
        self._pending = None
        if pending is None or self.rank != 0:
            return
        inputs = pending["inputs"]
        elapsed = elapsed_seconds if elapsed_seconds is not None else inputs.get("elapsed_seconds")
        metrics = step_metrics(
            elapsed_seconds=elapsed,
            **{key: value for key, value in inputs.items() if key != "elapsed_seconds"},
        )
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
            if elapsed and elapsed > 0:
                clean[f"phase_{name}_fraction"] = seconds / elapsed
        row = {"iteration": iteration, **clean}
        if phases:
            row["phase_seconds"] = phases
        self._local_path.parent.mkdir(parents=True, exist_ok=True)
        with self._local_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if self._swanlab is not None:
            self._swanlab.log(clean, step=iteration)

    def close(self, state: str = "success") -> None:
        if self.rank == 0:
            try:
                self.flush_step()
            except ValueError:
                self._pending = None
            if self._swanlab is not None:
                self._swanlab.close(state)
