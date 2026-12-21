# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Legacy exact-periodic source selection and episode block partitioning."""

from __future__ import annotations

import hashlib
from bisect import bisect_right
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
    """Partition ordered window spans using ordinary model data-parallel ranks."""

    def __init__(self, blocks: Sequence[tuple[int, int]], *, seed: int, total_streams: int) -> None:
        if type(total_streams) is not int or total_streams < 1:
            raise ValueError("total_streams must be a positive integer")
        if len(blocks) < total_streams:
            raise ValueError(f"{len(blocks)} episode blocks cannot populate {total_streams} logical streams")
        next_index = 0
        for start, length in blocks:
            if type(start) is not int or type(length) is not int or start != next_index or length < 1:
                raise ValueError("episode blocks must be positive contiguous window spans")
            next_index += length
        self.blocks = tuple(blocks)
        self.seed = seed
        self.total_streams = total_streams
        self._order = lru_cache(maxsize=2)(self._sort)
        self._partition = lru_cache(maxsize=4)(self._split)

    def _sort(self, epoch: int) -> tuple[int, ...]:
        return tuple(sorted(range(len(self.blocks)), key=lambda block: stable_seed("action-block", self.seed, epoch, block)))

    def block_ids(self, epoch: int, stream_id: int) -> tuple[int, ...]:
        if type(epoch) is not int or epoch < 0 or not 0 <= stream_id < self.total_streams:
            raise ValueError("invalid epoch or logical stream ID")
        return self._order(epoch)[stream_id :: self.total_streams]

    def _split(self, epoch: int, stream_id: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        starts = []
        ends = []
        end = 0
        for block in self.block_ids(epoch, stream_id):
            start, length = self.blocks[block]
            end += length
            starts.append(start)
            ends.append(end)
        return tuple(starts), tuple(ends)

    def stream_length(self, epoch: int, stream_id: int) -> int:
        return self._partition(epoch, stream_id)[1][-1]

    def index_at(self, epoch: int, stream_id: int, position: int) -> int:
        starts, ends = self._partition(epoch, stream_id)
        if not 0 <= position < ends[-1]:
            raise IndexError(f"stream position outside epoch: {position}")
        block = bisect_right(ends, position)
        previous_end = ends[block - 1] if block else 0
        return starts[block] + position - previous_end
