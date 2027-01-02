"""Immutable, version-bound balanced BFD schedules for external dialogue releases."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qwen_sft.assets import sha256_file

from .loader import Candidate, Delivered, Fetched
from .schedule import stable_seed


_SCHEMA = "qwen-sft-external-bfd-v1"
_WINDOW = 4096


def _json_copy(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _positive(*values):
    return all(type(value) is int and value > 0 for value in values)


def _validate_layout(dp_size, accumulation, budget, alignment):
    if not _positive(dp_size, accumulation, budget) or type(alignment) is not int or alignment not in (1, 4):
        raise ValueError("Invalid BFD topology or segment alignment")
    if budget % alignment:
        raise ValueError("Pack token budget must be aligned")


def _check_digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("BFD plan requires a lowercase SHA256 digest")


def _validate_exclusions(source_sizes, excluded_rows):
    if not isinstance(excluded_rows, list) or len(excluded_rows) != len(source_sizes):
        raise ValueError("BFD exclusions must identify each source's audited rows")
    for size, rows in zip(source_sizes, excluded_rows, strict=True):
        if (not isinstance(rows, list) or len(rows) == size
                or any(type(row) is not int or not 0 <= row < size for row in rows)
                or any(left >= right for left, right in zip(rows, rows[1:]))):
            raise ValueError("BFD exclusion coordinates must be ordered, unique and within the source")


def _eligible_rows(source_sizes, excluded_rows):
    _validate_exclusions(source_sizes, excluded_rows)
    eligible = []
    for size, rows in zip(source_sizes, excluded_rows, strict=True):
        valid = np.ones(size, dtype=np.bool_)
        valid[rows] = False
        eligible.append(np.flatnonzero(valid))
    return eligible


def _mix(source_lengths, flags, counts, ratios, seed, epoch, eligible=None):
    """Choose each source without replacement until its current permutation ends."""
    cycles = counts[0] // ratios[0]
    period = np.repeat(np.arange(len(counts)), ratios)
    docs = np.empty((sum(counts), 4), dtype=np.int64)
    sources = np.tile(period, (cycles, 1))
    np.random.default_rng(stable_seed("dialogue-mix", seed, epoch)).permuted(sources, axis=1, out=sources)
    docs[:, 0] = sources.ravel()
    for source, (lengths, image_flags) in enumerate(zip(source_lengths, flags, strict=True)):
        rng = np.random.default_rng(stable_seed("dialogue-source", seed, epoch, source))
        positions = np.flatnonzero(docs[:, 0] == source)
        pool = eligible[source] if eligible is not None else len(lengths)
        size = len(lengths) if eligible is None else len(pool)
        for start in range(0, len(positions), size):
            dest = positions[start:start + size]
            rows = rng.permutation(pool)[:len(dest)]
            docs[dest, 1] = rows
            docs[dest, 2] = lengths[rows]
            docs[dest, 3] = image_flags[rows]
    return docs


def _pack_window(indices, costs, vision, budget, require_vision):
    """Best-fit decreasing in one bounded window, preserving the visual path on all ranks."""
    ordered = sorted(indices, key=costs.__getitem__, reverse=True)
    if require_vision:
        # Establish real-image packs before trying text-only rows. This lets us
        # distribute an image from a pack with multiple image rows if needed.
        ordered.sort(key=lambda index: not vision[index])
    free = []
    packs = []
    image_counts = []
    for index in ordered:
        length = int(costs[index])
        image = bool(vision[index])
        fit = bisect_left(free, (length, -1))
        if fit < len(free):
            remaining, pack_id = free.pop(fit)
            packs[pack_id].append(index)
            image_counts[pack_id] += image
            insort(free, (remaining - length, pack_id))
            continue
        if not require_vision or image:
            insort(free, (budget - length, len(packs)))
            packs.append([index])
            image_counts.append(int(image))
            continue
        # An image donor must retain another real image, and both rows must
        # fit in the new pack. Fail closed when no safe donor exists.
        donor = min(
            ((int(costs[row]), donor_id, row, remaining)
             for remaining, donor_id in free if image_counts[donor_id] >= 2
             for row in packs[donor_id] if vision[row]),
            default=None,
        )
        if donor is None or length + donor[0] > budget:
            raise ValueError("BFD cannot fill a visual pack with a planned text-only dialogue")
        donor_cost, donor_id, row, remaining = donor
        free.remove((remaining, donor_id))
        packs[donor_id].remove(row)
        image_counts[donor_id] -= 1
        insort(free, (remaining + donor_cost, donor_id))
        insort(free, (budget - length - donor_cost, len(packs)))
        packs.append([row, index])
        image_counts.append(1)
    return packs


def _pack_epoch(docs, dp_size, accumulation, budget, alignment, require_vision, seed):
    costs = docs[:, 2] + (-docs[:, 2] % alignment)
    vision = docs[:, 3] == 1
    packs = []
    # Bound the packing search while preserving all rows in the final window.
    for start in range(0, len(docs), _WINDOW):
        indices = range(start, min(start + _WINDOW, len(docs)))
        packs.extend(_pack_window(indices, costs, vision, budget, require_vision))
    update = dp_size * accumulation
    needed = -len(packs) % update
    for pack_id in range(len(packs)):
        if not needed:
            break
        pack = packs[pack_id]
        # Split full-dialogue tails rather than dropping them or duplicating
        # data to round the epoch to a whole optimizer update.
        can_split = int(vision[pack].sum()) - 1 if require_vision else len(pack) - 1
        count = min(max(can_split, 0), needed)
        if count:
            split = [index for index in pack if not require_vision or vision[index]][:count]
            selected = set(split)
            packs[pack_id] = [index for index in pack if index not in selected]
            packs.extend([index] for index in split)
            needed -= count
    if needed or not packs:
        raise ValueError("BFD cannot build a complete DP × GA update without discarding or duplicating dialogues")
    # Balance peers within a microstep, then randomize microstep/rank order.
    loads = np.array([costs[pack].sum() for pack in packs], dtype=np.int64)
    steps = loads.argsort(kind="stable").reshape(-1, dp_size)
    rng = np.random.default_rng(seed)
    rng.shuffle(steps, axis=0)
    rng.permuted(steps, axis=1, out=steps)
    order = np.fromiter((item for pack_id in steps.ravel() for item in packs[pack_id]), dtype=np.int64)
    if len(order) != len(docs) or not np.array_equal(np.sort(order), np.arange(len(docs))):
        raise RuntimeError("BFD did not retain each scheduled occurrence exactly once")
    offsets = np.cumsum([0, *(len(packs[i]) for i in steps.ravel())], dtype=np.int64)
    return docs[order], offsets


def write_bfd_plan(
    path, *, lengths, ratios, identity, dp_size, accumulation, budget, seed=42, epochs=1,
    cycles=None, segment_alignment=1, image_flags=None, require_vision=True, excluded_rows=None,
):
    """Write a complete plan from token lengths measured by the training encoder.

    Supply arrays in the same source order as the provider. The first source
    determines the number of ratio cycles by default. An incomplete ratio cycle
    consumes the next source permutation rather than dropping a dialogue.
    Audited exclusions retain their original coordinates and have zero lengths.
    """
    _validate_layout(dp_size, accumulation, budget, segment_alignment)
    if not isinstance(identity, Mapping) or not identity:
        raise ValueError("A versioned release and encoder identity is required")
    if type(seed) is not int or seed < 0 or not _positive(epochs) or type(require_vision) is not bool:
        raise ValueError("Invalid BFD seed, epoch count or vision policy")
    sources = tuple(np.asarray(source) for source in lengths)
    if not sources or len(sources) != len(ratios) or not _positive(*ratios):
        raise ValueError("Every source requires a positive ratio")
    if any(source.ndim != 1 or not len(source) or source.dtype.kind not in ("i", "u") for source in sources):
        raise ValueError("Each source requires a one-dimensional array of measured dialogue lengths")
    eligible = (_eligible_rows([len(source) for source in sources], excluded_rows)
                if excluded_rows is not None else None)
    for index, source in enumerate(sources):
        lengths = source if eligible is None else source[eligible[index]]
        if lengths.min() < 1 or lengths.max() > budget:
            raise ValueError("Each source requires positive measured dialogue lengths within the pack budget")
        if eligible is not None and np.any(source[excluded_rows[index]] != 0):
            raise ValueError("Audited excluded rows must have zero length")
    if require_vision and image_flags is None:
        raise ValueError("Visual BFD requires the encoder's image-presence flag for every dialogue")
    if image_flags is None:
        flags = tuple(np.full(len(source), -1, dtype=np.int8) for source in sources)
    else:
        flags = tuple(np.asarray(source) for source in image_flags)
        if len(flags) != len(sources) or any(
            flag.shape != source.shape or flag.dtype.kind not in ("b", "i", "u")
            or np.any((flag != 0) & (flag != 1)) for flag, source in zip(flags, sources, strict=True)
        ):
            raise ValueError("Image flags must match the measured rows")
    divisor = gcd(*ratios)
    ratio = tuple(weight // divisor for weight in ratios)
    if cycles is None:
        first_count = len(sources[0]) if eligible is None else len(eligible[0])
        cycles = (first_count + ratio[0] - 1) // ratio[0]
    if not _positive(cycles):
        raise ValueError("BFD cycles must be a positive integer")
    counts = tuple(cycles * weight for weight in ratio)
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bfd-", dir=path.parent) as staging:
        root = Path(staging)
        rows = np.lib.format.open_memmap(
            root / "dialogs.npy", mode="w+", dtype=np.int64, shape=(sum(counts) * epochs, 4),
        )
        offset_parts = [np.array([0], dtype=np.int64)]
        epoch_updates = []
        stride = sum(counts)
        try:
            for epoch in range(epochs):
                docs = _mix(sources, flags, counts, ratio, seed, epoch, eligible)
                packed, offsets = _pack_epoch(
                    docs, dp_size, accumulation, budget, segment_alignment, require_vision,
                    stable_seed("dialogue-bfd", seed, epoch),
                )
                rows[epoch * stride:(epoch + 1) * stride] = packed
                offset_parts.append(offsets[1:] + epoch * stride)
                epoch_updates.append((len(offsets) - 1) // (dp_size * accumulation))
            rows.flush()
        finally:
            del rows
        np.save(root / "offsets.npy", np.concatenate(offset_parts), allow_pickle=False)
        meta = {
            "schema": _SCHEMA,
            "identity": _json_copy(dict(identity)),
            "dp_size": dp_size,
            "accumulation": accumulation,
            "budget": budget,
            "segment_alignment": segment_alignment,
            "seed": seed,
            "require_vision": require_vision,
            "source_lengths": [len(source) for source in sources],
            "ratios": list(ratio),
            "counts_per_epoch": list(counts),
            "epochs": epoch_updates,
            "updates": sum(epoch_updates),
            "files": {name: sha256_file(root / f"{name}.npy") for name in ("dialogs", "offsets")},
        }
        if excluded_rows is not None:
            meta["excluded_rows"] = excluded_rows
        manifest = json.dumps(meta, sort_keys=True, allow_nan=False, indent=2) + "\n"
        (root / "plan.json").write_text(manifest)
        root.rename(path)
    return sha256(manifest.encode()).hexdigest()


@dataclass(frozen=True)
class BFDPlan:
    meta: dict
    sha256: str
    docs: np.ndarray
    offsets: np.ndarray
    _index: Callable[[int, int], int] | None = field(default=None, repr=False, compare=False)

    @property
    def order_version(self):
        if self._index is None:
            return None
        from .packed_qsa_order import ORDER_VERSION

        return ORDER_VERSION

    def with_balanced_packs(self, path):
        from .packed_qsa_order import register_pack_index

        return replace(self, _index=register_pack_index(path, self))

    def pack_index(self, slot, rank):
        if self._index is not None:
            return self._index(slot, rank)
        return slot * self.meta["dp_size"] + rank

    @property
    def updates(self):
        return self.meta["updates"]

    def pack(self, slot, rank):
        pos = self.pack_index(slot, rank)
        return self.docs[self.offsets[pos]:self.offsets[pos + 1]]


def read_bfd_plan_manifest(path, *, expected_sha256):
    """Read the authenticated epoch schedule without opening the packed rows."""
    _check_digest(expected_sha256)
    raw = (Path(path) / "plan.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("BFD plan.json SHA256 differs from the pinned plan")
    meta = json.loads(raw)
    if not isinstance(meta, dict) or meta.get("schema") != _SCHEMA:
        raise ValueError("Invalid BFD plan schema")
    epochs = meta.get("epochs")
    if (not isinstance(epochs, list) or not epochs or not _positive(*epochs)
            or not _positive(meta.get("updates")) or sum(epochs) != meta["updates"]):
        raise ValueError("Invalid BFD epoch counts")
    return meta, digest


def open_bfd_plan(path, *, identity, dp_size, accumulation, budget, expected_sha256, segment_alignment=1):
    """Check a caller-pinned plan, including every row boundary and padded pack cost."""
    _validate_layout(dp_size, accumulation, budget, segment_alignment)
    root = Path(path)
    meta, digest = read_bfd_plan_manifest(root, expected_sha256=expected_sha256)
    if any(meta.get(key) != value for key, value in {
        "identity": _json_copy(dict(identity)),
        "dp_size": dp_size,
        "accumulation": accumulation,
        "budget": budget,
        "segment_alignment": segment_alignment,
    }.items()):
        raise ValueError("BFD plan does not match the release, encoder, topology or budget")
    if type(meta.get("require_vision")) is not bool:
        raise ValueError("Invalid BFD plan vision policy")
    sizes = meta.get("source_lengths")
    counts = meta.get("counts_per_epoch")
    ratios = meta.get("ratios")
    epochs = meta.get("epochs")
    if (not all(isinstance(values, list) and values and _positive(*values) for values in (sizes, counts, ratios))
            or len(sizes) != len(counts) or len(sizes) != len(ratios)
            or any(count % ratio or count // ratio != counts[0] // ratios[0]
                   for count, ratio in zip(counts, ratios, strict=True))):
        raise ValueError("Invalid BFD source counts")

    def load(name):
        file = root / f"{name}.npy"
        expected = meta["files"][name]
        _check_digest(expected)
        if sha256_file(file) != expected:
            raise ValueError(f"BFD {name} SHA256 differs from the plan manifest")
        return np.load(file, mmap_mode="r", allow_pickle=False)

    docs = load("dialogs")
    offsets = load("offsets")
    pack_count = meta["updates"] * dp_size * accumulation
    if (docs.dtype != np.int64 or docs.shape != (sum(counts) * len(epochs), 4)
            or offsets.dtype != np.int64 or offsets.shape != (pack_count + 1,)
            or offsets[0] != 0 or offsets[-1] != len(docs) or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("Invalid BFD dialogue array or nonempty pack boundaries")
    sizes = np.asarray(sizes, dtype=np.int64)
    if "excluded_rows" in meta:
        _validate_exclusions(sizes, meta["excluded_rows"])
    excluded = meta.get("excluded_rows", [])
    counts = np.asarray(counts, dtype=np.int64)
    first_pack = 0
    for epoch_updates in epochs:
        end_pack = first_pack + epoch_updates * dp_size * accumulation
        observed = np.zeros_like(sizes)
        for start_pack in range(first_pack, end_pack, _WINDOW):
            last_pack = min(start_pack + _WINDOW, end_pack)
            bounds = offsets[start_pack:last_pack + 1]
            rows = docs[bounds[0]:bounds[-1]]
            sources, indices, lengths, images = rows.T
            if (np.any(sources < 0) or np.any(sources >= len(sizes))
                    or np.any(indices < 0) or np.any(indices >= sizes[sources])
                    or np.any(lengths < 1) or np.any(lengths > budget)
                    or np.any((images < (0 if meta["require_vision"] else -1)) | (images > 1))):
                raise ValueError("BFD row is outside its source or encoder limits")
            if any(omitted and np.isin(indices[sources == source], omitted).any()
                   for source, omitted in enumerate(excluded)):
                raise ValueError("BFD schedules an audited excluded dialogue")
            starts = bounds[:-1] - bounds[0]
            pack_costs = np.add.reduceat(lengths + (-lengths % segment_alignment), starts)
            if np.any(pack_costs > budget):
                raise ValueError("BFD pack exceeds the aligned token budget")
            if meta["require_vision"] and not np.all(np.logical_or.reduceat(images == 1, starts)):
                raise ValueError("BFD pack has no real image input")
            observed += np.bincount(sources, minlength=len(sizes))
        if not np.array_equal(observed, counts):
            raise ValueError("BFD epoch disagrees with its planned source ratio")
        first_pack = end_pack
    return BFDPlan(meta, digest, docs, offsets)


class BFDLoader:
    """Ordered lookahead over a verified plan, with optimizer-committed cursors.

    The fetch callable can be used from several CPU threads. It must return a
    distinct, independently shifted sample with stable media and tokenization.
    """

    pack_layout = None

    def __init__(self, plan, *, dp_rank, fetch, collate, workers=0, prefetch=0, prefetch_collate=False):
        self.plan = plan
        self.dp_rank = dp_rank
        self.dp_size = plan.meta["dp_size"]
        self.grad_accumulation = plan.meta["accumulation"]
        if type(dp_rank) is not int or not 0 <= dp_rank < self.dp_size:
            raise ValueError("Invalid ordinary DP rank")
        if any(type(x) is not int or x < 0 for x in (workers, prefetch)) or bool(workers) != bool(prefetch):
            raise ValueError("Set both BFD worker count and prefetch pack count, or disable both")
        self._fetch = fetch
        self._collate = collate
        self._workers = workers
        self._prefetch = prefetch
        self._pool = None
        self._prefetch_collate = prefetch_collate
        self._collator = None
        self._ahead = deque()
        self._pending = []
        self._iteration = 0
        self._epoch_ends = np.cumsum(plan.meta["epochs"])
        self._started = False
        self._closed = False

    @property
    def iteration(self):
        return self._iteration

    @property
    def committed_global_id(self):
        return self.iteration * self.grad_accumulation - 1

    @property
    def pending(self):
        return tuple(self._pending)

    def __iter__(self):
        return self

    def _fill(self, slot):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="dialogue-fetch")
            if self._prefetch_collate:
                # Collation constructs mRoPE and hashes the full image tensor. Keep
                # its CPU work out of the training thread and preserve pack order.
                self._collator = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dialogue-collate")
        while len(self._ahead) < self._prefetch and slot + len(self._ahead) < self.plan.updates * self.grad_accumulation:
            index = slot + len(self._ahead)
            rows = self.plan.pack(index, self.dp_rank)
            pending = tuple(self._pool.submit(self._fetch, int(source), int(row)) for source, row, _, _ in rows)
            if self._collator is not None:
                pending = self._collator.submit(self._prepare, index, rows, pending)
            self._ahead.append(pending)

    def _prepare(self, slot, rows, futures):
        # A prefetched slot may already belong to the next epoch. Do not read or
        # mutate the consumer cursor here, even when prefetch crosses a commit.
        results = (tuple(future.result() for future in futures) if futures is not None else
                   tuple(self._fetch(int(source), int(index)) for source, index, _, _ in rows))
        records = []
        pack_index = self.plan.pack_index(slot, self.dp_rank)
        start = int(self.plan.offsets[pack_index])
        epoch = int(np.searchsorted(self._epoch_ends, slot // self.grad_accumulation, side="right"))
        for offset, ((source, index, expected, image), result) in enumerate(zip(rows, results, strict=True)):
            if not isinstance(result, Fetched) or result.token_count != expected or result.batch.lengths.physical != expected:
                raise ValueError("Encoded dialogue length differs from the verified BFD plan")
            has_image = bool(result.batch.image_grid_thw.shape[0])
            if image >= 0 and has_image != bool(image):
                raise ValueError("Encoded dialogue visual input differs from the verified BFD plan")
            candidate = Candidate(start + offset, int(source), 0, epoch, start + offset, int(index), 0)
            records.append(Delivered(self.dp_rank, candidate, result.key, result.chunk, result.trace, (), 0))
        batch, trace = self._collate(results)
        if self.plan.meta["require_vision"] and not batch.image_grid_thw.shape[0]:
            raise ValueError("A planned BFD microbatch is missing its real image input")
        if batch.input_ids.shape != (1, self.plan.meta["budget"]):
            raise ValueError("The external collator did not produce the configured fixed pack size")
        first = records[0]
        candidate = Candidate(slot, first.candidate.source, 0, first.candidate.epoch,
                              first.candidate.position, first.candidate.index, 0)
        metadata = dict(trace, bfd_pack=pack_index, bfd_plan_sha256=self.plan.sha256)
        if self.plan.order_version is not None:
            metadata["bfd_order_version"] = self.plan.order_version
        return batch, Delivered(self.dp_rank, candidate, first.key, first.chunk, metadata, (), 0, tuple(records))

    def __next__(self):
        if self._closed:
            raise RuntimeError("BFD loader is closed")
        if len(self._pending) == self.grad_accumulation:
            raise RuntimeError("Optimizer update is awaiting commit")
        if self.iteration == self.plan.updates:
            raise StopIteration
        self._started = True
        slot = self.committed_global_id + 1 + len(self._pending)
        try:
            if self._workers:
                self._fill(slot)
                item = self._ahead.popleft()
                if self._collator is not None:
                    batch, record = item.result()
                else:
                    batch, record = self._prepare(slot, self.plan.pack(slot, self.dp_rank), item)
                self._fill(slot + 1)
            else:
                batch, record = self._prepare(slot, self.plan.pack(slot, self.dp_rank), None)
            self._pending.append(record)
        except BaseException:
            self.abort()
            raise
        return batch

    def stage_replica(self, record):
        """Record an already-produced batch broadcast from the TP data owner."""
        slot = self.committed_global_id + 1 + len(self._pending)
        if (self._closed or len(self._pending) == self.grad_accumulation or self.iteration == self.plan.updates
                or record.rank != self.dp_rank or record.global_id != slot
                or record.trace.get("bfd_plan_sha256") != self.plan.sha256
                or record.trace.get("bfd_order_version") != self.plan.order_version
                or record.trace.get("bfd_pack") != self.plan.pack_index(slot, self.dp_rank)):
            raise ValueError("TP broadcast batch does not match this BFD plan and cursor")
        self._started = True
        self._pending.append(record)

    def commit_update(self, iteration):
        if (self._closed or type(iteration) is not int or iteration != self.iteration + 1
                or len(self._pending) != self.grad_accumulation):
            raise RuntimeError("BFD commit requires exactly one complete optimizer update")
        records = self.pending
        self._pending.clear()
        self._iteration = iteration
        return records

    def _state(self, iteration):
        return {
            "schema": _SCHEMA,
            "iteration": iteration,
            "committed_global_id": iteration * self.grad_accumulation - 1,
            "plan_sha256": self.plan.sha256,
            **({"order_version": self.plan.order_version} if self.plan.order_version is not None else {}),
            "dp_rank": self.dp_rank,
            "dp_size": self.dp_size,
            "grad_accumulation": self.grad_accumulation,
        }

    def save_state(self):
        if self._closed or self._pending:
            raise RuntimeError("BFD cursor can only be saved at a committed optimizer boundary")
        return self._state(self.iteration)

    def restore_state(self, state):
        if self._closed or self._started:
            raise RuntimeError("Restore the BFD cursor before starting data preparation")
        iteration = state.get("iteration") if isinstance(state, Mapping) else None
        if type(iteration) is not int or not 0 <= iteration <= self.plan.updates or dict(state) != self._state(iteration):
            raise ValueError("BFD resume cursor does not match the authenticated plan or rank")
        self._iteration = iteration

    def close(self):
        self._closed = True
        if self._collator is not None:
            self._collator.shutdown(wait=True, cancel_futures=True)
            self._collator = None
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._ahead.clear()

    def abort(self):
        self.close()
        self._pending.clear()
