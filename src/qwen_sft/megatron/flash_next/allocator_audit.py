"""Opt-in rank-local CUDA allocator counters without CUDA synchronization.

Peak values are allocator lifetime peaks since the last external reset, not
necessarily the peak of an individual step. Deltas for counters or peaks are
withheld if a sampled value decreases. An external reset followed by growth
past the prior sample before the next sample cannot be detected.
"""
import json
from pathlib import Path
import time

import torch


CURRENT_FIELDS = ('allocated_bytes.all.current', 'reserved_bytes.all.current')
PEAK_FIELDS = ('allocated_bytes.all.peak', 'reserved_bytes.all.peak')
COUNTER_FIELDS = ('num_alloc_retries', 'num_ooms')
REQUIRED_FIELDS = CURRENT_FIELDS + PEAK_FIELDS + COUNTER_FIELDS


def _read_stats(stats_fn):
    raw = stats_fn()
    if not isinstance(raw, dict):
        raise ValueError('CUDA allocator stats must be a dictionary')
    result = {}
    for key in REQUIRED_FIELDS:
        value = raw.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f'missing or invalid CUDA allocator statistic: {key}')
        result[key] = value
    if (result['allocated_bytes.all.peak'] < result['allocated_bytes.all.current']
            or result['reserved_bytes.all.peak'] < result['reserved_bytes.all.current']):
        raise ValueError('allocator peak cannot be below current bytes')
    return result


def _delta(current, previous):
    if previous is None:
        return None, []
    result, decreased = {}, []
    for key in REQUIRED_FIELDS:
        difference = current[key] - previous[key]
        # Current bytes may legitimately decrease after freeing memory. Peaks
        # and cumulative counters should be monotonic between external resets.
        if key not in CURRENT_FIELDS and difference < 0:
            result[key] = None
            decreased.append(key)
        else:
            result[key] = difference
    return result, decreased


class AllocatorAudit:
    """Write an append-only rank-local begin/end trace for a fresh diagnostic."""

    def __init__(self, out: Path, *, rank, world_size, stats_fn=None, clock_ns=None):
        if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
            raise ValueError('invalid allocator-audit rank/world')
        self.rank, self.world_size = rank, world_size
        self.stats_fn = stats_fn if stats_fn is not None else lambda: torch.cuda.memory_stats(torch.cuda.current_device())
        self.clock_ns = clock_ns if clock_ns is not None else time.monotonic_ns
        directory = Path(out) / 'cuda_allocator_audit'
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f'rank_{rank:05d}.jsonl'
        # Reserve a fresh rank-specific file; never replace existing evidence.
        with self.path.open('x', encoding='utf-8'):
            pass
        self.last_end = None
        self.last_iteration = 0
        self.pending = None

    def _write(self, record):
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
            stream.flush()

    def begin(self, iteration):
        if type(iteration) is not int or iteration != self.last_iteration + 1 or self.pending is not None:
            raise RuntimeError('allocator audit requires sequential fresh step starts')
        current = _read_stats(self.stats_fn)
        delta, decreased = _delta(current, self.last_end)
        clock = self.clock_ns()
        if type(clock) is not int or clock < 0:
            raise ValueError('invalid allocator-audit monotonic clock')
        self._write({'schema_version': 1, 'event': 'begin', 'rank': self.rank, 'world_size': self.world_size,
                     'iteration': iteration, 'monotonic_ns': clock, 'wall_time_ns': time.time_ns(), 'stats': current,
                     'delta_since_previous_end': delta, 'decreased_since_previous_end': decreased})
        self.pending = (iteration, current, clock, decreased)

    def end(self, iteration, *, successful):
        if type(successful) is not bool or self.pending is None or self.pending[0] != iteration:
            raise RuntimeError('allocator audit requires a matching step end')
        current = _read_stats(self.stats_fn)
        delta, decreased = _delta(current, self.pending[1])
        between, between_decreased = _delta(current, self.last_end)
        if between is not None:
            # A reset observed at the begin boundary remains a reset for the
            # end-to-end interval even if the counter has since grown again.
            between_decreased = sorted(set(between_decreased) | set(self.pending[3]) | set(decreased))
            for key in between_decreased:
                between[key] = None
        clock = self.clock_ns()
        if type(clock) is not int or clock < self.pending[2]:
            raise ValueError('allocator-audit clock moved backwards')
        self._write({'schema_version': 1, 'event': 'end', 'rank': self.rank, 'world_size': self.world_size,
                     'iteration': iteration, 'monotonic_ns': clock, 'wall_time_ns': time.time_ns(),
                     'successful': successful,
                     'stats': current, 'delta_since_step_begin': delta,
                     'decreased_since_step_begin': decreased,
                     'delta_since_previous_end': between,
                     'decreased_since_previous_end': between_decreased})
        self.last_end = current
        self.last_iteration = iteration
        self.pending = None
