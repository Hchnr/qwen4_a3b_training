"""Action128 generation metrics with explicit row and scalar denominators."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from qwen4_train.sft.action_text import ActionChunk, ActionTextError, CHAT_END_ID, parse_actions


@dataclass
class ErrorTotals:
    count: int = 0
    absolute: float = 0.0
    squared: float = 0.0

    def add(self, delta: float) -> None:
        self.count += 1
        self.absolute += abs(delta)
        self.squared += delta * delta

    def merge(self, other: ErrorTotals) -> None:
        self.count += other.count
        self.absolute += other.absolute
        self.squared += other.squared

    def report(self) -> dict:
        return {
            "elements": self.count,
            "mae": self.absolute / self.count if self.count else None,
            "rmse": math.sqrt(self.squared / self.count) if self.count else None,
        }


@dataclass
class AnswerMetrics:
    error: str | None
    input_rows: int
    output_rows: int
    missing_rows: int
    extra_rows: int
    reference_elements: int
    generated_elements: int
    matched_elements: int
    structure_exact: bool
    values_exact: bool
    time_errors_us: list[int]
    normalized: ErrorTotals = field(default_factory=ErrorTotals)
    quantization: ErrorTotals = field(default_factory=ErrorTotals)
    physical_by_dim: dict[int, ErrorTotals] = field(default_factory=dict)
    reference_at_clip_bound: int = 0

    def report(self) -> dict:
        return {
            "parse_error": self.error,
            "reference_rows": self.input_rows,
            "generated_rows": self.output_rows,
            "missing_rows": self.missing_rows,
            "extra_rows": self.extra_rows,
            "reference_elements": self.reference_elements,
            "generated_elements": self.generated_elements,
            "matched_elements": self.matched_elements,
            "structure_exact": self.structure_exact,
            "values_exact": self.values_exact,
            "absolute_time_error_us": _percentiles(self.time_errors_us),
            "normalized": self.normalized.report(),
            "reference_quantization": self.quantization.report(),
            "reference_at_clip_bound_elements": self.reference_at_clip_bound,
            "physical_by_dim": {str(dimension): totals.report() for dimension, totals in sorted(self.physical_by_dim.items())},
        }


def _percentiles(values: Sequence[float]) -> dict:
    if not len(values):
        return {"count": 0, "p50": None, "p95": None}
    p50, p95 = np.quantile(values, [0.5, 0.95]).tolist()
    return {"count": len(values), "p50": p50, "p95": p95}


def score_answer(
    reference: ActionChunk,
    generated_text: str,
    *,
    end_token_id: int | None,
    truth_actions: np.ndarray | None = None,
    transform: Mapping | None = None,
) -> AnswerMetrics:
    """Evaluate a generated answer against the exact requested row range.

    ``truth_actions`` can provide pre-quantization normalized values. Physical
    metrics invert the publishing transform and stay per dimension. Saturated
    reference values describe the published clip bound without recovering the
    original out-of-range value.
    """
    parse_kwargs = {"row_start": reference.row_start, "row_end": reference.row_end, "numeric_scale": reference.numeric_scale}
    expected = parse_actions(reference.body, end_token_id=CHAT_END_ID, **parse_kwargs)
    error = None
    try:
        actual = parse_actions(generated_text, end_token_id=end_token_id, **parse_kwargs).rows
    except ActionTextError as exc:
        error = exc.code
        actual = ()

    reference_rows = {row.index: row for row in expected.rows}
    generated_rows = {row.index: row for row in actual}
    common = reference_rows.keys() & generated_rows.keys()
    dimensions_exact = reference_rows.keys() == generated_rows.keys() and all(
        reference_rows[index].dimensions == generated_rows[index].dimensions for index in common
    )
    score = AnswerMetrics(
        error=error,
        input_rows=len(reference_rows),
        output_rows=len(generated_rows),
        missing_rows=len(reference_rows.keys() - generated_rows.keys()),
        extra_rows=len(generated_rows.keys() - reference_rows.keys()),
        reference_elements=sum(len(row.values) for row in expected.rows),
        generated_elements=sum(len(row.values) for row in actual),
        matched_elements=0,
        structure_exact=error is None and dimensions_exact,
        values_exact=error is None and dimensions_exact and all(
            reference_rows[index].values == generated_rows[index].values for index in common
        ),
        time_errors_us=[abs(reference_rows[index].time_us - generated_rows[index].time_us) for index in sorted(common)],
    )
    for index, row in reference_rows.items():
        replacement = generated_rows.get(index)
        generated_values = dict(zip(replacement.dimensions, replacement.values, strict=True)) if replacement else {}
        for dimension, value in zip(row.dimensions, row.values, strict=True):
            canonical = value / reference.numeric_scale
            target = float(truth_actions[index, dimension]) if truth_actions is not None else canonical
            if truth_actions is not None:
                score.quantization.add(canonical - target)
            normalization_active = transform is not None and bool(transform["normalization_mask"][dimension])
            if normalization_active and transform.get("clip_policy") != "none" and target in {
                transform.get("clip_min"), transform.get("clip_max"),
            }:
                score.reference_at_clip_bound += 1
            if dimension not in generated_values:
                continue
            prediction = generated_values[dimension] / reference.numeric_scale
            score.matched_elements += 1
            score.normalized.add(prediction - target)
            if transform is not None:
                # Bias cancels when computing an error in source units.
                scale = float(transform["scale"][dimension]) if normalization_active else 1.0
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError("invalid normalization scale for physical-space error")
                score.physical_by_dim.setdefault(dimension, ErrorTotals()).add((prediction - target) / scale)
    return score


def summarize_answers(entries: Sequence[tuple[str, AnswerMetrics]]) -> dict:
    parse_errors = Counter()
    reference_elements = generated_elements = matching_elements = 0
    reference_rows = generated_rows = missing_rows = extra_rows = 0
    correct = exact_values = clipped_elements = 0
    normalized, quantization = ErrorTotals(), ErrorTotals()
    physical = defaultdict(lambda: defaultdict(ErrorTotals))
    time_errors = []
    for domain, score in entries:
        if score.error:
            parse_errors[score.error] += 1
        correct += score.structure_exact
        exact_values += score.values_exact
        reference_elements += score.reference_elements
        generated_elements += score.generated_elements
        matching_elements += score.matched_elements
        reference_rows += score.input_rows
        generated_rows += score.output_rows
        missing_rows += score.missing_rows
        extra_rows += score.extra_rows
        clipped_elements += score.reference_at_clip_bound
        normalized.merge(score.normalized)
        quantization.merge(score.quantization)
        time_errors.extend(score.time_errors_us)
        for dimension, totals in score.physical_by_dim.items():
            physical[domain][dimension].merge(totals)
    count = len(entries)
    parsed = count - parse_errors.total()
    return {
        "requests": count,
        "parseable": parsed,
        "parseable_rate": parsed / count if count else None,
        "parse_errors": dict(parse_errors),
        "structure_exact": correct,
        "structure_exact_rate": correct / count if count else None,
        "values_exact": exact_values,
        "values_exact_rate": exact_values / count if count else None,
        "reference_elements": reference_elements,
        "generated_elements": generated_elements,
        "matched_elements": matching_elements,
        "dimension_recall": matching_elements / reference_elements if reference_elements else None,
        "dimension_precision": matching_elements / generated_elements if generated_elements else None,
        "reference_rows": reference_rows,
        "generated_rows": generated_rows,
        "missing_rows": missing_rows,
        "extra_rows": extra_rows,
        "absolute_time_error_us": _percentiles(time_errors),
        "normalized": normalized.report(),
        "reference_quantization": quantization.report(),
        "reference_at_clip_bound_elements": clipped_elements,
        "physical_by_domain_and_dim": {
            domain: {str(dimension): totals.report() for dimension, totals in sorted(dimensions.items())}
            for domain, dimensions in sorted(physical.items())
        },
    }


def summarize_latencies(first_token_seconds: Sequence[float], total_seconds: Sequence[float]) -> dict:
    return {"first_token_seconds": _percentiles(first_token_seconds), "total_seconds": _percentiles(total_seconds)}
