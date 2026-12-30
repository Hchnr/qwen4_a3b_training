"""Bounded grace evidence for one node-local, no-save GA2 diagnostic.

These markers only say the requested training entrypoint returned normally or
raised SystemExit(0), and all local final trace rows match. They do not mean
that torchrun exited, CUDA teardown finished, or the run succeeded.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time


def _write_exclusive(path, obj):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())


def _read_regular(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('non-regular or oversized evidence file')
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('oversized evidence file')
    return raw


def start_rank(directory, rank, local_rank, world_size, *, pid=None, start_ticks=None):
    if (type(rank) is not int or type(local_rank) is not int or world_size != 16
            or not 0 <= rank < 16 or local_rank != rank % 8):
        raise ValueError('invalid diagnostic rank identity')
    pid = os.getpid() if pid is None else pid
    if start_ticks is None:
        text = Path(f'/proc/{pid}/stat').read_text()
        start_ticks = int(text[text.rfind(')') + 2:].split()[19])
    if type(pid) is not int or pid <= 1 or type(start_ticks) is not int or start_ticks <= 0:
        raise ValueError('invalid process identity')
    identity = {'rank': rank, 'local_rank': local_rank, 'world_size': world_size,
                'pid': pid, 'start_ticks': start_ticks}
    _write_exclusive(Path(directory) / f'start_{rank:05d}.json', identity)
    return identity


def check_trace(trace, rank, final_step):
    if type(final_step) is not int or not 1 <= final_step <= 128:
        raise ValueError('invalid final step')
    raw = _read_regular(Path(trace), 8 * 1024 * 1024)
    def bad_constant(value):
        raise ValueError(f'nonfinite JSON constant: {value}')
    rows = [json.loads(line,parse_constant=bad_constant) for line in raw.splitlines()]
    if len(rows) != 2 * final_step:
        raise ValueError('GA2 trace does not contain exactly two microbatches per step')
    for index, row in enumerate(rows):
        step = index // 2 + 1
        if (not isinstance(row,dict) or any(type(row.get(key)) is not int for key in
                ('rank','iteration','optimizer_step','global_id'))
                or row.get('rank') != rank or row.get('iteration') != step or row.get('optimizer_step') != step
                or row.get('global_id') != index):
            raise ValueError('rank, iteration, optimizer step or global ID differs')
        loss=row.get('loss');norm=row.get('grad_norm')
        if (isinstance(loss,bool) or not isinstance(loss,(int,float)) or not math.isfinite(loss)
                or (norm is not None and (isinstance(norm,bool) or not isinstance(norm,(int,float))
                                          or not math.isfinite(norm) or norm<0))):
            raise ValueError('nonfinite or invalid loss/gradient norm')
    return hashlib.sha256(raw).hexdigest()


def finish_rank(directory, identity, trace, final_step, *, now_ns=None):
    trace_sha = check_trace(trace, identity['rank'], final_step)
    now_ns = time.monotonic_ns() if now_ns is None else now_ns
    if type(now_ns) is not int or now_ns <= 0:
        raise ValueError('invalid monotonic completion time')
    marker = {**identity, 'final_step': final_step, 'trace_sha256': trace_sha,
              'training_entrypoint': 'returned_or_systemexit_zero', 'finished_monotonic_ns': now_ns}
    _write_exclusive(Path(directory) / f'finish_{identity["rank"]:05d}.json', marker)


def run_and_mark(function, directory, identity, trace, final_step):
    try:
        result = function()
    except SystemExit as exc:
        if exc.code is None or (type(exc.code) is int and exc.code == 0):
            finish_rank(directory, identity, trace, final_step)
        raise
    else:
        finish_rank(directory, identity, trace, final_step)
        return result


def local_ranks_finished(directory, trace_directory, node, final_step, now_ns):
    if type(node) is not int or node not in (0, 1):
        return None
    seen = set()
    finished_at = []
    try:
        for rank in range(8 * node, 8 * node + 8):
            start = json.loads(_read_regular(Path(directory) / f'start_{rank:05d}.json', 4096))
            finish = json.loads(_read_regular(Path(directory) / f'finish_{rank:05d}.json', 4096))
            if (set(start) != {'rank', 'local_rank', 'world_size', 'pid', 'start_ticks'}
                    or start['rank'] != rank or start['local_rank'] != rank % 8
                    or start['world_size'] != 16 or type(start['pid']) is not int or start['pid'] <= 1
                    or type(start['start_ticks']) is not int or start['start_ticks'] <= 0
                    or (start['pid'], start['start_ticks']) in seen):
                return None
            seen.add((start['pid'], start['start_ticks']))
            finished = finish.get('finished_monotonic_ns')
            if type(finished) is not int or not 0 < finished <= now_ns:
                return None
            expected = {**start, 'final_step': final_step,
                        'trace_sha256': check_trace(Path(trace_directory) / f'dp_rank_{rank:05d}.jsonl',
                                                   rank, final_step),
                        'training_entrypoint': 'returned_or_systemexit_zero', 'finished_monotonic_ns': finished}
            if finish != expected:
                return None
            finished_at.append(finished)
        return max(finished_at)
    except (OSError, ValueError, KeyError, TypeError):
        return None


class TeardownGrace:
    def __init__(self, seconds):
        if not 0 < seconds <= 300:
            raise ValueError('teardown grace must be in (0, 300] seconds')
        self.duration_ns = int(seconds * 1e9)
        self.start_ns = None

    def defer(self, reason, now_ns, finished_ns):
        if reason != 'gpu samples stale' or finished_ns is None or not 0 < finished_ns <= now_ns:
            return False
        if self.start_ns is None:
            self.start_ns = finished_ns
        elif self.start_ns != finished_ns:
            return False
        return now_ns - self.start_ns < self.duration_ns
