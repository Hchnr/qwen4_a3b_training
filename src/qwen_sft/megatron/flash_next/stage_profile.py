"""Opt-in, host-clock diagnostics for the transactional update staging path.

No CUDA synchronization is introduced.  In particular, NCCL work can still be
asynchronous when the Python call returns; ``host_result`` includes the
existing device-to-host result wait and is not a standalone network latency.
"""

import json
import os
from pathlib import Path
import time


class StageProfiler:
    def __init__(self, directory, rank, first, last, *, clock=time.perf_counter_ns):
        path = Path(directory)
        if not path.is_absolute() or not path.is_dir():
            raise ValueError('stage profile directory must be an existing absolute path')
        if type(rank) is not int or rank < 0 or type(first) is not int or type(last) is not int or not 1 <= first <= last:
            raise ValueError('invalid stage profile rank or step window')
        self.rank, self.first, self.last, self.clock = rank, first, last, clock
        self.path = path / f'stage-rank-{rank:05d}.jsonl'
        # Do not overwrite an earlier run or follow a pre-existing symlink.
        self._file = self.path.open('x', encoding='utf-8', buffering=1)
        self.record = None

    @classmethod
    def from_environment(cls):
        directory = os.environ.get('QWEN_FLASH_STAGE_PROFILE_DIR')
        window = os.environ.get('QWEN_FLASH_STAGE_PROFILE_WINDOW')
        if directory is None and window is None:
            return None
        if not directory or not window:
            raise ValueError('stage profiling requires both directory and FIRST:LAST window')
        try:
            rank = int(os.environ['RANK'])
            first, last = (int(v) for v in window.split(':'))
        except (KeyError, ValueError) as exc:
            raise ValueError('stage profiling requires RANK and a FIRST:LAST window') from exc
        return cls(directory, rank, first, last)

    def begin(self, iteration):
        if self.record is not None:
            raise RuntimeError('previous profiled update not finished')
        if self.first <= iteration <= self.last:
            self.record = {'iteration': iteration, 'rank': self.rank,
                           'started_ns': self.clock(), 'microbatches': []}

    def mark(self, name):
        if self.record is not None:
            self.record[name] = self.clock()

    def microbatch(self, name):
        if self.record is not None:
            batches = self.record['microbatches']
            if name == 'fetch_started_ns':
                batches.append({})
            batches[-1][name] = self.clock()

    def consumed(self, index):
        if self.record is not None:
            self.record['microbatches'][index]['consumed_ns'] = self.clock()

    def finish(self):
        if self.record is None:
            return
        self.record['finished_ns'] = self.clock()
        self.record['clock'] = 'perf_counter_ns_node_local'
        self.record['schema'] = 1
        self._file.write(json.dumps(self.record, separators=(',', ':')) + '\n')
        self.record = None

    def close(self):
        self._file.close()
