"""Action128's canonical sparse text protocol."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from operator import index
import hashlib
import json
import math
import re

import numpy as np

FORMAT = "act128-v1"
DIMENSIONS = 128
NUMERIC_SCALE = 1000
CHAT_END_ID = 248046
WINDOW_US = 2_000_000
MAX_ANSWER_BYTES = 1_048_576
MAX_ANSWER_ELEMENTS = 524_288
_MAX_INTEGER_DIGITS = 18
_INTEGER = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


class ActionTextError(ValueError):
    """A protocol error with a stable reporting code."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class ActionChunk:
    body: str
    row_start: int | None = None
    row_end: int | None = None
    numeric_scale: int = NUMERIC_SCALE

    def __post_init__(self):
        _check_scale(self.numeric_scale)
        _check_range(self.row_start, self.row_end)

    @property
    def request(self) -> str:
        if self.row_start is None:
            return "all"
        return f"{self.row_start}..{self.row_end}"


@dataclass(frozen=True)
class ActionRow:
    index: int
    time_us: int
    dimensions: tuple[int, ...]
    values: tuple[int, ...]


@dataclass(frozen=True)
class ParsedActions:
    rows: tuple[ActionRow, ...]
    numeric_scale: int

    def densify(self, padded_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return values, their validity mask and a float64 time array in seconds."""
        if padded_rows < 0 or (self.rows and self.rows[-1].index >= padded_rows):
            raise ActionTextError("ROW_RANGE")
        values = np.zeros((padded_rows, DIMENSIONS), dtype=np.float64)
        valid = np.zeros(values.shape, dtype=bool)
        times = np.full(padded_rows, np.nan, dtype=np.float64)
        for row in self.rows:
            values[row.index, row.dimensions] = np.asarray(row.values, dtype=np.float64) / self.numeric_scale
            valid[row.index, row.dimensions] = True
            times[row.index] = row.time_us * 1e-6
        return values, valid, times


def _check_scale(numeric_scale: int) -> None:
    if isinstance(numeric_scale, (bool, np.bool_)) or index(numeric_scale) <= 0:
        raise ValueError("numeric_scale must be a positive integer")


def _check_range(row_start: int | None, row_end: int | None) -> None:
    if row_start is None and row_end is None:
        return
    if row_start is None or row_end is None or not 0 <= index(row_start) <= index(row_end):
        raise ActionTextError("ROW_RANGE", "expected inclusive nonnegative row bounds")


def _dimension_text(dimensions: tuple[int, ...]) -> str:
    parts = []
    for _, group in groupby(enumerate(dimensions), key=lambda pair: pair[1] - pair[0]):
        run = [dimension for _, dimension in group]
        parts.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return ",".join(parts)


def _integer(text: str, error_code: str = "INTEGER") -> int:
    unsigned = text[1:] if text.startswith("-") else text
    if len(unsigned) > _MAX_INTEGER_DIGITS:
        raise ActionTextError("INTEGER_LENGTH")
    if _INTEGER.fullmatch(text) is None:
        raise ActionTextError(error_code)
    return int(text)


def _parse_dimensions(text: str) -> tuple[int, ...]:
    dimensions = []
    for part in text.split(","):
        lo_text, separator, hi_text = part.partition("-")
        lo = _integer(lo_text, "DIMENSIONS")
        hi = _integer(hi_text, "DIMENSIONS") if separator else lo
        if not 0 <= lo <= hi < DIMENSIONS or (dimensions and lo <= dimensions[-1]):
            raise ActionTextError("DIMENSIONS")
        dimensions.extend(range(lo, hi + 1))
    parsed = tuple(dimensions)
    if _dimension_text(parsed) != text:
        raise ActionTextError("DIMENSIONS", "noncanonical dimension set")
    return parsed


def _quantize(value: float, scale: int) -> int:
    # Transform output is FP32. Python float multiplication and round use
    # binary64 and ties-to-even even when the input is a NumPy scalar.
    scaled = float(value) * scale
    if not math.isfinite(scaled):
        raise ActionTextError("NONFINITE")
    quantized = round(scaled)
    if abs(quantized) >= 10**_MAX_INTEGER_DIGITS:
        raise ActionTextError("INTEGER_LENGTH")
    return quantized


def _time_us(value: float) -> int:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < -1e-8 or seconds > 2:
        raise ActionTextError("TIME_RANGE")
    return round(max(seconds, 0.0) * 1e6)


def encode_state(
    state: np.ndarray | None, state_mask: np.ndarray | None, *, numeric_scale: int = NUMERIC_SCALE
) -> str:
    """Format a single observed state after the publisher's transform."""
    _check_scale(numeric_scale)
    if state is None and state_mask is None:
        return "state=none"
    values = np.asarray(state, dtype=np.float32)
    valid = np.asarray(state_mask)
    if values.shape != (DIMENSIONS,) or valid.shape != values.shape or valid.dtype != np.bool_:
        raise ActionTextError("STATE_SHAPE")
    dimensions = tuple(np.flatnonzero(valid).tolist())
    if not dimensions:
        return "state=none"
    numbers = ",".join(str(_quantize(values[d], numeric_scale)) for d in dimensions)
    return f"state_d={_dimension_text(dimensions)}\nstate={numbers}"


def _action_arrays(actions, loss_mask, time_s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(actions, dtype=np.float32)
    valid = np.asarray(loss_mask)
    times = np.asarray(time_s, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != DIMENSIONS
        or valid.shape != values.shape
        or valid.dtype != np.bool_
        or times.shape != (values.shape[0],)
    ):
        raise ActionTextError("ACTION_SHAPE")
    return values, valid, times


def _encode_range(
    values: np.ndarray,
    valid: np.ndarray,
    times: np.ndarray,
    row_start: int | None,
    row_end: int | None,
    numeric_scale: int,
) -> str:
    start, stop = (0, len(values)) if row_start is None else (row_start, row_end + 1)
    lines = []
    previous_dimensions = ()
    previous_time = -1
    for row_index in np.flatnonzero(valid[start:stop].any(axis=1)).tolist():
        row_index += start
        dimensions = tuple(np.flatnonzero(valid[row_index]).tolist())
        if dimensions != previous_dimensions:
            lines.append(f"d={_dimension_text(dimensions)}")
            previous_dimensions = dimensions
        time = _time_us(times[row_index])
        if time < previous_time:
            raise ActionTextError("TIME_ORDER")
        previous_time = time
        numbers = ",".join(str(_quantize(values[row_index, d], numeric_scale)) for d in dimensions)
        lines.append(f"{row_index}@{time} {numbers}")
    if not lines:
        raise ActionTextError("DROP_SAMPLE", "no supervised action elements")
    return "\n".join(lines)


def encode_actions(
    actions: np.ndarray,
    loss_mask: np.ndarray,
    time_s: np.ndarray,
    *,
    row_start: int | None = None,
    row_end: int | None = None,
    numeric_scale: int = NUMERIC_SCALE,
) -> str:
    """Serialize only supervised elements at their original window row indices."""
    _check_scale(numeric_scale)
    _check_range(row_start, row_end)
    return _encode_range(*_action_arrays(actions, loss_mask, time_s), row_start, row_end, numeric_scale)


def _nonempty_chunk_starts(valid: np.ndarray, rows_per_chunk: int) -> list[int]:
    if index(rows_per_chunk) < 1:
        raise ValueError("rows_per_chunk must be positive")
    rows = np.flatnonzero(valid.any(axis=1))
    if not len(rows):
        raise ActionTextError("DROP_SAMPLE", "no supervised action elements")
    return (np.unique(rows // rows_per_chunk) * rows_per_chunk).tolist()


def enumerate_chunks(
    actions: np.ndarray,
    loss_mask: np.ndarray,
    time_s: np.ndarray,
    *,
    rows_per_chunk: int = 2,
    numeric_scale: int = NUMERIC_SCALE,
) -> tuple[ActionChunk, ...]:
    arrays = _action_arrays(actions, loss_mask, time_s)
    _check_scale(numeric_scale)
    starts = _nonempty_chunk_starts(arrays[1], rows_per_chunk)
    chunks = []
    for start in starts:
        end = start + rows_per_chunk - 1
        chunks.append(ActionChunk(_encode_range(*arrays, start, end, numeric_scale), start, end, numeric_scale))
    return tuple(chunks)


def select_chunk(
    actions: np.ndarray,
    loss_mask: np.ndarray,
    time_s: np.ndarray,
    *,
    seed: int,
    source_position: int,
    episode_index: int,
    window_index: int,
    epoch: int,
    rows_per_chunk: int = 2,
    numeric_scale: int = NUMERIC_SCALE,
) -> ActionChunk:
    """Sample a nonempty request with the same order at every DP coordinate."""
    arrays = _action_arrays(actions, loss_mask, time_s)
    _check_scale(numeric_scale)
    starts = _nonempty_chunk_starts(arrays[1], rows_per_chunk)
    key = [FORMAT, index(seed), index(source_position), index(episode_index), index(window_index)]
    digest = hashlib.blake2b(json.dumps(key, separators=(",", ":")).encode("utf-8"), digest_size=8)
    start = starts[(int.from_bytes(digest.digest(), "big") + index(epoch)) % len(starts)]
    end = start + rows_per_chunk - 1
    return ActionChunk(_encode_range(*arrays, start, end, numeric_scale), start, end, numeric_scale)


def parse_actions(
    body: str,
    *,
    end_token_id: int | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
    padded_rows: int | None = None,
    numeric_scale: int = NUMERIC_SCALE,
    max_bytes: int = MAX_ANSWER_BYTES,
    max_elements: int = MAX_ANSWER_ELEMENTS,
) -> ParsedActions:
    """Parse body text using its actual generated stop ID and optional request bounds.

    The stop ID comes from the decoded token sequence. A literal spelling in
    body text carries no protocol significance.
    """
    if end_token_id != CHAT_END_ID:
        raise ActionTextError("TERMINATION")
    _check_scale(numeric_scale)
    _check_range(row_start, row_end)
    if not body:
        raise ActionTextError("EMPTY")
    if len(body) > max_bytes:
        raise ActionTextError("BYTE_LIMIT")
    # Protocol characters are exclusively ASCII, so accepted code points
    # already have a one-to-one relationship with the byte limit.
    if not body.isascii():
        raise ActionTextError("SYNTAX")
    rows: list[ActionRow] = []
    dimensions: tuple[int, ...] = ()
    pending_header = False
    elements = 0
    for line in body.split("\n"):
        if line.startswith("d="):
            replacement = _parse_dimensions(line[2:])
            if pending_header or dimensions == replacement:
                raise ActionTextError("HEADER", "unexpected dimension header")
            dimensions = replacement
            pending_header = True
            continue
        if not dimensions:
            raise ActionTextError("HEADER", "missing first dimension header")
        coordinate, separator, numbers = line.partition(" ")
        row_text, at, time_text = coordinate.partition("@")
        if not at or not separator:
            raise ActionTextError("SYNTAX")
        row = _integer(row_text)
        time = _integer(time_text)
        if row < 0 or (padded_rows is not None and row >= padded_rows):
            raise ActionTextError("ROW_RANGE")
        if row_start is not None and not row_start <= row <= row_end:
            raise ActionTextError("ROW_RANGE")
        if rows and row <= rows[-1].index:
            raise ActionTextError("ROW_ORDER")
        if not 0 <= time <= WINDOW_US:
            raise ActionTextError("TIME_RANGE")
        if rows and time < rows[-1].time_us:
            raise ActionTextError("TIME_ORDER")
        fields = numbers.split(",")
        if len(fields) != len(dimensions):
            raise ActionTextError("VALUE_COUNT")
        elements += len(fields)
        if elements > max_elements:
            raise ActionTextError("ELEMENT_LIMIT")
        rows.append(ActionRow(row, time, dimensions, tuple(_integer(field) for field in fields)))
        pending_header = False
    if pending_header:
        raise ActionTextError("HEADER", "dimension header without a following row")
    if not rows:
        raise ActionTextError("EMPTY")
    return ParsedActions(tuple(rows), numeric_scale)


def merge_chunks(*chunks: ParsedActions) -> ParsedActions:
    """Merge independently parsed requests and reject overlapping row identities."""
    if not chunks:
        raise ActionTextError("EMPTY")
    scale = chunks[0].numeric_scale
    if any(chunk.numeric_scale != scale for chunk in chunks):
        raise ActionTextError("SCALE")
    rows = sorted((row for chunk in chunks for row in chunk.rows), key=lambda row: row.index)
    for left, right in zip(rows, rows[1:]):
        if left.index == right.index:
            raise ActionTextError("ROW_ORDER")
        if left.time_us > right.time_us:
            raise ActionTextError("TIME_ORDER")
    return ParsedActions(tuple(rows), scale)
