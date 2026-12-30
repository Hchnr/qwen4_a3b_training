"""Per-rank, bounded optimizer allocation progress for experimental runs."""
import json
import os
from pathlib import Path
import time

import torch.distributed as dist


def optimizer_progress_writer(checkpoint_directory, *, diagnostic_output=None):
    if checkpoint_directory is None and diagnostic_output is None:
        raise ValueError('bounded CPU optimizer requires an output checkpoint directory')
    if checkpoint_directory is not None and diagnostic_output is not None:
        raise ValueError('diagnostic progress cannot share checkpoint output')
    directory = (Path(diagnostic_output) if diagnostic_output is not None
                 else Path(checkpoint_directory).parent) / 'cpu_optimizer_events'

    def record(event):
        if not dist.is_initialized():
            raise RuntimeError('optimizer progress requires an initialized WORLD group')
        rank = dist.get_rank()
        directory.mkdir(parents=True, exist_ok=True)
        status = {}
        try:
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith(('VmRSS:', 'VmLck:', 'VmPin:')):
                    key, value = line.split(':', 1)
                    status[key] = value.strip()
        except OSError:
            status['error'] = 'unavailable'
        try:
            cgroup_current = int(Path('/sys/fs/cgroup/memory.current').read_text().strip())
        except (OSError, ValueError):
            cgroup_current = None
        payload = {'wall_time_ns': time.time_ns(), 'rank': rank, 'pid': os.getpid(),
                   'process_status': status, 'cgroup_memory_current_bytes': cgroup_current, **event}
        with (directory / f'rank_{rank:05d}.jsonl').open('a') as stream:
            stream.write(json.dumps(payload, separators=(',', ':')) + '\n')
            stream.flush()

    return record
