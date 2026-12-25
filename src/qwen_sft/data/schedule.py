# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Legacy exact-periodic source selection and episode block partitioning."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache, reduce
from math import gcd

import numpy as np


def stable_seed(namespace: str, *parts: object) -> int:
    digest = hashlib.blake2b(digest_size=8, person=b"cosmosdl")
    for index, part in enumerate((namespace, *parts)):
        if index:
            digest.update(b"\0")
        digest.update(str(part).encode("utf-8"))
    return int.from_bytes(digest.digest(), "big")


class SourceSchedule:
    def __init__(
        self,
        ratios: Sequence[int],
        seed: int = 42,
        mode: str = "weighted",
        fixed_sources: Sequence[int] = (),
    ) -> None:
        if not ratios or any(type(ratio) is not int or ratio <= 0 for ratio in ratios):
            raise ValueError("source ratios must be positive integers")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if mode not in ("weighted", "coverage", "fixed"):
            raise ValueError(f"unknown source schedule mode {mode!r}")
        if mode == "fixed" and not fixed_sources:
            raise ValueError("fixed mode requires an explicit source sequence")
        if any(type(pos) is not int or not 0 <= pos < len(ratios) for pos in fixed_sources):
            raise ValueError("fixed mode source position outside manifest")
        if fixed_sources and mode != "fixed":
            raise ValueError("fixed_sources is only valid in fixed mode")
        self.ratios = tuple(ratios)
        self.seed = seed
        self.mode = mode
        self.fixed_sources = tuple(fixed_sources)
        divisor = reduce(gcd, ratios)
        self._base = tuple(pos for pos, ratio in enumerate(ratios) for _ in range(ratio // divisor))
        self._weighted_order = lru_cache(maxsize=2)(self._shuffle)

    @property
    def period(self) -> int:
        return len(self._base)

    def _shuffle(self, cycle: int) -> tuple[int, ...]:
        order = list(self._base)
        np.random.RandomState(stable_seed("microbatch", self.seed, cycle) % 2**32).shuffle(order)
        return tuple(order)

    def cycle_order(self, cycle: int) -> tuple[int, ...]:
        if type(cycle) is not int or cycle < 0:
            raise ValueError("cycle must be a nonnegative integer")
        return self._weighted_order(cycle)

    def source_at(self, global_id: int) -> int:
        if type(global_id) is not int or global_id < 0:
            raise ValueError("global_id must be a nonnegative integer")
        if self.mode == "coverage":
            if global_id >= len(self.ratios):
                raise StopIteration
            return global_id
        if self.mode == "fixed":
            return self.fixed_sources[global_id % len(self.fixed_sources)]
        cycle, offset = divmod(global_id, self.period)
        return self.cycle_order(cycle)[offset]

    def identity(self) -> dict:
        return {
            "version": 1,
            "mode": self.mode,
            "seed": self.seed,
            "ratios": list(self.ratios),
            "period": self.period,
            "fixed_sources": list(self.fixed_sources),
            "numpy_version": np.__version__,
        }


class EpisodeSharder:
    """Partition ordered window spans using ordinary model data-parallel ranks.

    Contiguous int64 input arrays are retained as read-only views. Their owner
    must hold their contents fixed for the lifetime of the sharder.
    """

    def __init__(self, blocks: Sequence[tuple[int, int]] | np.ndarray, *, seed: int, total_streams: int) -> None:
        if type(total_streams) is not int or total_streams < 1:
            raise ValueError("total_streams must be a positive integer")
        if len(blocks) < total_streams:
            raise ValueError(f"{len(blocks)} episode blocks cannot populate {total_streams} logical streams")
        spans = np.asarray(blocks)
        if spans.shape != (len(blocks), 2) or spans.dtype.kind not in "iu":
            raise ValueError("episode blocks require integer [start, length] pairs")
        max_index = np.iinfo(np.int64).max
        if spans.dtype.kind == "u" and np.any(spans > max_index):
            raise ValueError("episode block indices exceed int64")
        self.blocks = np.ascontiguousarray(spans, dtype="<i8").view()
        self.blocks.setflags(write=False)
        starts, lengths = self.blocks.T
        if (starts[0] != 0 or np.any(lengths < 1) or np.any(starts < 0)
                or np.any(np.diff(starts) != lengths[:-1])
                or int(starts[-1]) + int(lengths[-1]) > max_index):
            raise ValueError("episode blocks must be positive contiguous window spans")
        self.seed = seed
        self.total_streams = total_streams
        self._order = lru_cache(maxsize=2)(self._sort)
        self._partition = lru_cache(maxsize=4)(self._split)

    def _sort(self, epoch: int) -> np.ndarray:
        count = len(self.blocks)
        # Preserve stable_seed's exact byte stream while avoiding repeated
        # encoding and hashing of the common prefix for every episode block.
        prefix = hashlib.blake2b(digest_size=8, person=b"cosmosdl")
        for part in ("action-block", self.seed, epoch):
            prefix.update(str(part).encode("utf-8"))
            prefix.update(b"\0")

        def block_key(block):
            digest = prefix.copy()
            digest.update(str(block).encode("utf-8"))
            return int.from_bytes(digest.digest(), "big")

        keys = np.fromiter(
            (block_key(block) for block in range(count)),
            dtype=np.uint64,
            count=count,
        )
        return np.argsort(keys, kind="stable")

    def _block_ids(self, epoch: int, stream_id: int) -> np.ndarray:
        if type(epoch) is not int or epoch < 0 or not 0 <= stream_id < self.total_streams:
            raise ValueError("invalid epoch or logical stream ID")
        return self._order(epoch)[stream_id :: self.total_streams]

    def block_ids(self, epoch: int, stream_id: int) -> tuple[int, ...]:
        return tuple(self._block_ids(epoch, stream_id).tolist())

    def _split(self, epoch: int, stream_id: int) -> tuple[np.ndarray, np.ndarray]:
        starts, lengths = self.blocks[self._block_ids(epoch, stream_id)].T
        return starts, lengths.cumsum(dtype=np.int64)

    def stream_length(self, epoch: int, stream_id: int) -> int:
        return int(self._partition(epoch, stream_id)[1][-1])

    def index_at(self, epoch: int, stream_id: int, position: int) -> int:
        starts, ends = self._partition(epoch, stream_id)
        if not 0 <= position < ends[-1]:
            raise IndexError(f"stream position outside epoch: {position}")
        block = int(np.searchsorted(ends, position, side="right"))
        previous_end = ends[block - 1] if block else 0
        return int(starts[block]) + position - int(previous_end)
