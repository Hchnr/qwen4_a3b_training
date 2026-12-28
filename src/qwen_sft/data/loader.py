"""External iterator with disposable lookahead and optimizer-step commits."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from time import perf_counter
from typing import Any

import numpy as np

from .schedule import EpisodeSharder, SourceSchedule, stable_seed


@dataclass(frozen=True)
class Candidate:
    global_id: int
    source: int
    worker: int
    epoch: int
    position: int
    index: int
    seed: int


class SkipCandidate(Exception):
    """A fetch failure that can be replaced with a later window of the same source."""

    def __init__(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason:
            raise ValueError("candidate skip requires a reason")
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class Fetched:
    batch: Any
    key: str
    chunk: int
    trace: Mapping[str, Any] = field(default_factory=dict)
    token_count: int | None = None


@dataclass(frozen=True)
class Delivered:
    rank: int
    candidate: Candidate
    key: str
    chunk: int
    trace: Mapping[str, Any]
    skips: tuple[tuple[Candidate, str], ...]
    next_worker: int
    samples: tuple[Delivered, ...] = ()

    @property
    def global_id(self) -> int:
        return self.candidate.global_id

    def to_record(self) -> dict:
        candidate = self.candidate
        record = {
            **self.trace,
            "rank": self.rank,
            "global_id": candidate.global_id,
            "source": candidate.source,
            "key": self.key,
            "epoch": candidate.epoch,
            "position": candidate.position,
            "index": candidate.index,
            "worker": candidate.worker,
            "chunk": self.chunk,
            "skips": [
                {"epoch": skipped.epoch, "position": skipped.position, "index": skipped.index, "reason": reason}
                for skipped, reason in self.skips
            ],
        }
        if self.samples:
            record["samples"] = [sample.to_record() for sample in self.samples]
        return record


@dataclass
class _Slot:
    global_id: int
    source: int
    worker: int
    future: Future | None = None
    prepared: tuple[Fetched, Delivered] | None = None

    @property
    def stream(self) -> tuple[int, int]:
        return self.source, self.worker


@dataclass
class _LoaderStats:
    """Consumer wall times per update. Result timing covers only futures unfinished on arrival."""
    future_ready: int = 0
    future_not_ready: int = 0
    future_wait_seconds: float = 0.0
    collate_calls: int = 0
    collate_seconds: float = 0.0

    def result(self, future):
        if future.done():
            self.future_ready += 1
            return future.result()
        self.future_not_ready += 1
        start = perf_counter()
        result = future.result()
        self.future_wait_seconds += perf_counter() - start
        return result

    def collate(self, fn, samples):
        start = perf_counter()
        result = fn(samples)
        self.collate_seconds += perf_counter() - start
        self.collate_calls += 1
        return result


def _json_copy(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


class TransactionalLoader:
    """Advance durable state after exactly one optimizer update's microbatches.

    Prefetch uses CPU threads and consumes futures in slot order. A threaded
    fetch must be thread safe and derive stochastic transforms from its window
    identity, without shared RNG. The default path fetches synchronously.
    """

    def __init__(
        self,
        schedule: SourceSchedule,
        source_blocks: Mapping[int, Sequence[tuple[int, int]] | np.ndarray] | Sequence[Sequence[tuple[int, int]] | np.ndarray],
        fetch: Callable[[Candidate], Fetched],
        *,
        dp_rank: int,
        dp_size: int,
        grad_accumulation: int,
        fingerprints: Mapping[str, Any],
        execution: Mapping[str, Any] | None = None,
        logical_workers: Sequence[int] | None = None,
        max_candidate_skips: int = 0,
        physical_workers: int = 0,
        prefetch_limit: int = 0,
        wall_clock_replacement: bool = False,
        samples_per_microbatch: int = 1,
        pack_token_budget: int | None = None,
        pack_segment_alignment: int = 1,
        collate: Callable[[tuple[Fetched, ...]], tuple[Any, Mapping[str, Any]]] | None = None,
    ) -> None:
        if type(dp_size) is not int or type(dp_rank) is not int or not 0 <= dp_rank < dp_size:
            raise ValueError("invalid ordinary DP coordinates")
        if type(grad_accumulation) is not int or grad_accumulation < 1:
            raise ValueError("grad_accumulation must be a positive integer")
        if (type(samples_per_microbatch) is not int or samples_per_microbatch < 1
                or (samples_per_microbatch > 1 and collate is None)):
            raise ValueError("Packing requires a positive sample count and a collator")
        if pack_token_budget is not None and (
            type(pack_token_budget) is not int or pack_token_budget < 1 or collate is None
            or samples_per_microbatch != 1 or schedule.mode == "coverage"
        ):
            raise ValueError("Variable packing requires a positive token budget, a collator and a repeating schedule")
        if (type(pack_segment_alignment) is not int or pack_segment_alignment not in (1, 4)
                or pack_segment_alignment > 1 and (pack_token_budget is None or pack_token_budget % pack_segment_alignment)):
            raise ValueError("pack_segment_alignment requires an aligned variable packing budget")
        for value in (max_candidate_skips, physical_workers, prefetch_limit):
            if type(value) is not int or value < 0:
                raise ValueError("skip budget, physical workers and prefetch limit must be nonnegative integers")
        if bool(physical_workers) != bool(prefetch_limit):
            raise ValueError("threaded prefetch requires both physical_workers and prefetch_limit")
        if wall_clock_replacement:
            raise ValueError("wall-clock candidate replacement is unsupported")
        if not fingerprints:
            raise ValueError("strict replay requires source and model fingerprints")
        self.schedule = schedule
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.grad_accumulation = grad_accumulation
        self.fetch = fetch
        self.collate = collate
        self.samples_per_microbatch = samples_per_microbatch
        self.pack_token_budget = pack_token_budget
        self.pack_segment_alignment = pack_segment_alignment
        self.max_candidate_skips = max_candidate_skips
        self.physical_workers = physical_workers
        self.prefetch_limit = prefetch_limit
        source_count = len(schedule.ratios)
        requested = logical_workers if logical_workers is not None else [0] * source_count
        if len(requested) != source_count or any(type(count) is not int or count < 0 for count in requested):
            raise ValueError("logical_workers requires a count for each source")
        self._workers = tuple(max(1, count) for count in requested)
        if not isinstance(source_blocks, Mapping):
            source_blocks = dict(enumerate(source_blocks))
        active_sources = sorted(set(schedule.fixed_sources)) if schedule.mode == "fixed" else range(source_count)
        self._sharders = {}
        span_digest = hashlib.sha256()
        for source in active_sources:
            if source not in source_blocks:
                raise ValueError(f"source {source} is missing episode spans")
            try:
                self._sharders[source] = EpisodeSharder(
                    source_blocks[source], seed=schedule.seed, total_streams=dp_size * self._workers[source]
                )
            except ValueError as exc:
                raise ValueError(f"source {source}: {exc}") from exc
            spans = self._sharders[source].blocks
            span_digest.update(struct.pack("<QQ", source, len(spans)))
            span_digest.update(memoryview(spans).cast("B"))

        self._schedule_identity = schedule.identity()
        self._fingerprints = _json_copy(dict(fingerprints))
        self._execution = {
            "dp_rank": dp_rank,
            "dp_size": dp_size,
            "grad_accumulation": grad_accumulation,
            "logical_workers": list(self._workers),
            "max_candidate_skips": max_candidate_skips,
            "episode_spans_sha256": span_digest.hexdigest(),
            "settings": _json_copy(dict(execution or {})),
        }
        if samples_per_microbatch != 1:
            self._execution["samples_per_microbatch"] = samples_per_microbatch
        if pack_token_budget is not None:
            self._execution["pack_token_budget"] = pack_token_budget
        if pack_segment_alignment != 1:
            self._execution["pack_segment_alignment"] = pack_segment_alignment
        self._initial_cursors = {
            (source, worker): (0, -1)
            for source in active_sources
            for worker in range(self._workers[source])
        }
        self._committed_cursors = self._initial_cursors.copy()
        self._delivered_cursors = self._initial_cursors.copy()
        self._committed_workers = [0] * source_count
        self._planned_workers = [0] * source_count
        self._next_global_id = 0
        self._committed_global_id = -1
        self._committed_sample_global_id = -1
        self._iteration = 0
        self._skip_watermark = 0
        self._pending: list[Delivered] = []
        self.pack_layout = None
        self._slots: deque[_Slot] = deque()
        self._stats = _LoaderStats() if os.getenv("QWEN_SFT_LOADER_STATS") == "1" else None
        self._pool: ThreadPoolExecutor | None = None
        self._started = False
        self._exhausted = False
        self._closed = False

    def __iter__(self) -> TransactionalLoader:
        return self

    @property
    def pending(self) -> tuple[Delivered, ...]:
        return tuple(self._pending)

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def committed_global_id(self) -> int:
        return self._committed_global_id

    def _stream_id(self, source: int, worker: int) -> int:
        return self.dp_rank * self._workers[source] + worker

    def _resolve(self, slot: _Slot, cursor: tuple[int, int]) -> tuple[Fetched, Delivered]:
        epoch, position = cursor
        sharder = self._sharders[slot.source]
        stream_id = self._stream_id(slot.source, slot.worker)
        skips = []
        while True:
            if self.schedule.mode == "fixed":
                epoch, position = 0, 0
            else:
                position += 1
                if position == sharder.stream_length(epoch, stream_id):
                    epoch, position = epoch + 1, 0
            index = sharder.index_at(epoch, stream_id, position)
            seed = stable_seed("window", self.schedule.seed, slot.source, index, epoch)
            candidate = Candidate(slot.global_id, slot.source, slot.worker, epoch, position, index, seed)
            try:
                result = self.fetch(candidate)
            except SkipCandidate as exc:
                if self.schedule.mode == "fixed" or len(skips) >= self.max_candidate_skips:
                    raise RuntimeError(
                        f"source {slot.source}, slot {slot.global_id}, rank {self.dp_rank}: "
                        f"candidate skip budget exhausted ({exc.reason})"
                    ) from exc
                skips.append((candidate, exc.reason))
                continue
            if not isinstance(result, Fetched) or not result.key or type(result.chunk) is not int or result.chunk < 0:
                raise ValueError("fetch must return a Fetched batch with a key and nonnegative chunk index")
            delivered = Delivered(
                self.dp_rank,
                candidate,
                result.key,
                result.chunk,
                _json_copy(dict(result.trace)),
                tuple(skips),
                (slot.worker + 1) % self._workers[slot.source],
            )
            return result, delivered

    def _fill(self) -> None:
        while not self._exhausted and len(self._slots) < max(1, self.prefetch_limit):
            try:
                source = self.schedule.source_at(self._next_global_id)
            except StopIteration:
                self._exhausted = True
                break
            worker = self._planned_workers[source]
            self._slots.append(_Slot(self._next_global_id, source, worker))
            self._planned_workers[source] = (worker + 1) % self._workers[source]
            self._next_global_id += 1

        if self._pool is None:
            return
        fixed = self.schedule.mode == "fixed"
        active_streams = set()
        for slot in self._slots:
            # Fixed slots always read the same window and cannot advance on a skip.
            if slot.prepared is None and slot.future is None and (fixed or slot.stream not in active_streams):
                slot.future = self._pool.submit(self._resolve, slot, self._delivered_cursors[slot.stream])
            active_streams.add(slot.stream)

    def _peek_sample(self) -> tuple[Fetched, Delivered]:
        self._fill()
        if not self._slots:
            raise StopIteration
        slot = self._slots[0]
        if slot.prepared is None:
            try:
                if slot.future is None:
                    slot.prepared = self._resolve(slot, self._delivered_cursors[slot.stream])
                elif self._stats is None:
                    slot.prepared = slot.future.result()
                else:
                    slot.prepared = self._stats.result(slot.future)
            except BaseException:
                self.abort()
                raise
        return slot.prepared

    def _take_sample(self) -> tuple[Fetched, Delivered]:
        result, delivered = self._peek_sample()
        slot = self._slots.popleft()
        cursor = delivered.candidate.epoch, delivered.candidate.position
        self._delivered_cursors[slot.stream] = cursor
        self._fill()
        return result, delivered

    def _packed_width(self, result: Fetched, sample: Delivered) -> int:
        count = result.token_count
        if type(count) is not int or count < 1:
            raise ValueError(f"Source {sample.candidate.source}, window {sample.key}: missing positive sample token count")
        return count + (-count % self.pack_segment_alignment)

    def _add_fitting_samples(self, fetched: list[Fetched], samples: list[Delivered], budget: int) -> None:
        tokens = self._packed_width(fetched[0], samples[0])
        if tokens > budget:
            sample = samples[0]
            raise ValueError(
                f"Source {sample.candidate.source}, window {sample.key}: sample length {tokens} "
                f"exceeds pack token budget {budget}"
            )
        while tokens < budget:
            result, sample = self._peek_sample()
            count = self._packed_width(result, sample)
            if tokens + count > budget:
                break
            self._take_sample()
            fetched.append(result)
            samples.append(sample)
            tokens += count

    def __next__(self):
        if self.pack_layout is not None:
            if self._closed:
                raise RuntimeError("loader is closed")
            return self.pack_layout.next_batch(self)
        return self._next_canonical_batch()

    def _next_canonical_batch(self):
        if self._closed:
            raise RuntimeError("loader is closed")
        if len(self._pending) == self.grad_accumulation:
            raise RuntimeError("optimizer update is awaiting commit")
        self._started = True
        if self.physical_workers and self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.physical_workers, thread_name_prefix="action58-fetch")
        result, delivered = self._take_sample()
        if self.collate is None:
            self._pending.append(delivered)
            return result.batch
        fetched, samples = [result], [delivered]
        try:
            if self.pack_token_budget is not None:
                self._add_fitting_samples(fetched, samples, self.pack_token_budget)
            else:
                for _ in range(1, self.samples_per_microbatch):
                    result, sample = self._take_sample()
                    fetched.append(result)
                    samples.append(sample)
            if self._stats is None:
                batch, trace = self.collate(tuple(fetched))
            else:
                batch, trace = self._stats.collate(self.collate, tuple(fetched))
            trace = _json_copy(dict(trace))
        except StopIteration as exc:
            self.abort()
            raise RuntimeError("Source schedule ended within a packed microbatch") from exc
        except BaseException:
            self.abort()
            raise
        if self.samples_per_microbatch > 1 or self.pack_token_budget is not None:
            microbatch_id = self._committed_global_id + 1 + len(self._pending)
            candidate = replace(delivered.candidate, global_id=microbatch_id)
            delivered = replace(delivered, candidate=candidate, trace=trace, skips=(), samples=tuple(samples))
        else:
            delivered = replace(delivered, trace=trace)
        self._pending.append(delivered)
        return batch

    def stage_replica(self, record: Delivered) -> None:
        """Stage a batch already produced by the tensor-parallel loader owner."""
        if self._closed or len(self._pending) == self.grad_accumulation:
            raise RuntimeError("Replica loader cannot deliver another batch before commit")
        expected_slot = self._committed_global_id + 1 + len(self._pending)
        if record.rank != self.dp_rank or record.global_id != expected_slot:
            raise ValueError("Replica batch does not match the loader's DP rank and next slot")
        self._started = True
        self._pending.append(record)

    def commit_update(self, iteration: int) -> tuple[Delivered, ...]:
        """Called by the trainer after a successful optimizer update."""
        if self._closed or type(iteration) is not int or iteration != self._iteration + 1:
            raise RuntimeError(f"invalid optimizer iteration commit {iteration!r}, last was {self._iteration}")
        if self.pack_layout is not None:
            self.pack_layout.check_delivered(self.grad_accumulation)
        start = self._committed_global_id + 1
        expected = list(range(start, start + self.grad_accumulation))
        if [record.global_id for record in self._pending] != expected:
            raise RuntimeError(f"optimizer update requires exactly {self.grad_accumulation} consecutive delivered slots")
        if self._stats is not None:
            # Peeked lookahead belongs to the update that actually paid for it.
            # Attach once to the final pack, outside its per-sample trace.
            last = self._pending[-1]
            self._pending[-1] = replace(last, trace={**last.trace, "loader_stats": asdict(self._stats)})
            self._stats = _LoaderStats()
        committed = tuple(self._pending)
        for microbatch in committed:
            for record in microbatch.samples or (microbatch,):
                candidate = record.candidate
                self._committed_cursors[candidate.source, candidate.worker] = candidate.epoch, candidate.position
                self._committed_workers[candidate.source] = record.next_worker
                self._skip_watermark += len(record.skips)
                self._committed_sample_global_id = record.global_id
        self._committed_global_id = expected[-1]
        self._iteration = iteration
        self._pending.clear()
        return committed

    def save_state(self) -> dict:
        if self._closed or self._pending:
            raise RuntimeError("save_state requires an open loader at a committed optimizer boundary")
        state = {
            "schema": 1,
            "iteration": self._iteration,
            "committed_global_id": self._committed_global_id,
            "__schedule__": self._schedule_identity,
            "__fingerprints__": self._fingerprints,
            "__execution__": self._execution,
            "next_workers": self._committed_workers,
            "streams": [
                {"source": source, "worker": worker, "epoch": epoch, "position": position}
                for (source, worker), (epoch, position) in self._committed_cursors.items()
            ],
            "rng": "stateless-window-seed-v1",
            "skip_watermark": self._skip_watermark,
        }
        if self.pack_token_budget is not None:
            state["committed_sample_global_id"] = self._committed_sample_global_id
        return _json_copy(state)

    def restore_state(self, state: Mapping[str, Any]) -> None:
        if self._started or self._closed:
            raise RuntimeError("restore_state must precede data fetching")
        if not isinstance(state, Mapping) or type(state.get("schema")) is not int or state["schema"] != 1:
            raise ValueError("unsupported loader state schema")
        for field, expected in (
            ("__schedule__", self._schedule_identity),
            ("__fingerprints__", self._fingerprints),
            ("__execution__", self._execution),
            ("rng", "stateless-window-seed-v1"),
        ):
            if state.get(field) != expected:
                raise ValueError(f"loader state differs in {field}")

        iteration, last_slot, skipped = (state.get(key) for key in ("iteration", "committed_global_id", "skip_watermark"))
        if any(type(value) is not int for value in (iteration, last_slot, skipped)) or iteration < 0 or skipped < 0:
            raise ValueError("invalid loader state counters")
        if last_slot != iteration * self.grad_accumulation - 1:
            raise ValueError("loader checkpoint is not at a complete accumulation boundary")
        if self.pack_token_budget is None:
            last_sample = (last_slot + 1) * self.samples_per_microbatch - 1
        else:
            last_sample = state.get("committed_sample_global_id")
            if (
                type(last_sample) is not int
                or not last_slot <= last_sample < (last_slot + 1) * self.pack_token_budget
            ):
                raise ValueError("invalid committed sample position for variable packing")
        rotation = state.get("next_workers")
        if not isinstance(rotation, list) or len(rotation) != len(self._workers) or any(
            type(worker) is not int or not 0 <= worker < count
            for worker, count in zip(rotation, self._workers, strict=True)
        ):
            raise ValueError("invalid logical-worker rotation")

        streams = state.get("streams")
        if not isinstance(streams, list):
            raise ValueError("missing logical-stream cursor list")
        cursors = {}
        for record in streams:
            if not isinstance(record, Mapping):
                raise ValueError("invalid logical-stream cursor")
            source, worker, epoch, position = (record.get(key) for key in ("source", "worker", "epoch", "position"))
            if any(type(value) is not int for value in (source, worker, epoch, position)):
                raise ValueError("logical-stream cursors must contain integer coordinates")
            stream = source, worker
            if stream not in self._initial_cursors or stream in cursors:
                raise ValueError("unknown or duplicate logical-stream cursor")
            if epoch < 0 or position < -1 or (position == -1 and epoch != 0):
                raise ValueError("invalid logical-stream cursor position")
            if position >= 0 and position >= self._sharders[source].stream_length(epoch, self._stream_id(source, worker)):
                raise ValueError("logical-stream cursor exceeds its epoch length")
            cursors[stream] = epoch, position
        if cursors.keys() != self._initial_cursors.keys():
            raise ValueError("checkpoint is missing logical-stream cursors")

        self._committed_cursors = dict(sorted(cursors.items()))
        self._delivered_cursors = self._committed_cursors.copy()
        self._committed_workers = rotation.copy()
        self._planned_workers = rotation.copy()
        self._iteration = iteration
        self._committed_global_id = last_slot
        self._committed_sample_global_id = last_sample
        self._next_global_id = last_sample + 1
        self._skip_watermark = skipped

    def close(self) -> None:
        self._shutdown(wait=True)

    def abort(self) -> None:
        self._shutdown(wait=False)

    def _shutdown(self, *, wait: bool) -> None:
        self._closed = True
        self._stats = None
        if self._pool is not None:
            self._pool.shutdown(wait=wait, cancel_futures=True)
        self._slots.clear()
