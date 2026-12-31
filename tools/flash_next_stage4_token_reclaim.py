"""Default-off no-save 3K token-boundary allocator experiment.

The original pinned finalizer is unchanged except for its unique token
all-reduce call. Timed step wall clocks include this whole callback, including
synchronization, cache release, sampling and per-step logging. This is not a
proof that 3K fits or a production training implementation.
"""
from contextlib import contextmanager
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import stat
import time
import types

from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic

PINNED = 'bed6e8bfde238af8fbd9056ac995dc5e82e27eeeb6848440e145b95b082a14b5'
OLD = '        torch.distributed.all_reduce(num_tokens, group=dp_cp_group)\n'
NEW = '        _research_token_boundary(num_tokens, dp_cp_group, pg_collection)\n'


def isolated_function(module, boundary):
    source = Path(module.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != PINNED:
        raise ValueError('pinned finalizer source differs')
    text = source.decode('utf-8')
    if text.count(OLD) != 1:
        raise ValueError('unique token all-reduce not found')
    namespace = types.ModuleType(module.__name__ + '_research_token_reclaim')
    namespace.__package__, namespace.__file__ = module.__package__, module.__file__
    exec(compile(text.replace(OLD, NEW, 1), module.__file__ + ':research', 'exec'), namespace.__dict__)
    namespace.__dict__['_research_token_boundary'] = boundary
    return namespace.finalize_model_grads


def _private_directory(output):
    output = Path(output)
    root = output.parent.resolve(strict=True)
    if (output.name != 'training' or not root.is_relative_to('/tmp') or root != output.parent
            or root.stat().st_uid != os.geteuid() or stat.S_IMODE(root.stat().st_mode) & 0o077):
        raise ValueError('private token-reclaim output rejected')
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try: os.mkdir('research_token_reclaim', mode=0o700, dir_fd=root_fd)
        except FileExistsError: pass
        directory = os.open('research_token_reclaim', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
            os.close(directory)
            raise ValueError('private token-reclaim directory rejected')
        return directory
    finally:
        os.close(root_fd)


class Boundary:
    def __init__(self, *, diagnostic, variant, steps, torch_api, rank):
        if (type(diagnostic) is not MemoryDiagnostic or not diagnostic.local_output or variant != 'B'
                or type(steps) is not int or not 1 <= steps <= 60 or diagnostic.stop_step != steps
                or type(rank) is not int or not 0 <= rank < 16):
            raise ValueError('token reclaim requires the guarded 3K no-save scope')
        self.torch, self.rank, self.steps = torch_api, rank, steps
        self.count, self.successes, self.measurements = 0, 0, []
        directory = _private_directory(diagnostic.output)
        try:
            self.fd = os.open(f'rank_{rank:05d}.jsonl', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                              0o600, dir_fd=directory)
        finally:
            os.close(directory)

    def snapshot(self):
        cuda = self.torch.cuda
        free, total = cuda.mem_get_info()
        stats = cuda.memory_stats()
        return {'device_free': int(free), 'device_total': int(total),
                'allocated': int(cuda.memory_allocated()), 'reserved': int(cuda.memory_reserved()),
                'active_bytes': int(stats.get('active_bytes.all.current', 0)),
                'inactive_split_bytes': int(stats.get('inactive_split_bytes.all.current', 0)),
                'alloc_retries': int(stats.get('num_alloc_retries', 0)), 'ooms': int(stats.get('num_ooms', 0))}

    def _write(self, record):
        data = (json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
        if os.write(self.fd, data) != len(data):
            raise RuntimeError('token reclaim diagnostic write incomplete')

    def __call__(self, num_tokens, group, pg_collection=None):
        started = time.monotonic_ns()
        self.count += 1
        if self.count > self.steps:
            raise RuntimeError('token reclaim step limit exceeded')
        record = {'rank': self.rank, 'step': self.count, 'status': 'INCOMPLETE'}
        cuda, dist = self.torch.cuda, self.torch.distributed
        try:
            from megatron.core import parallel_state
            expected = parallel_state.get_data_parallel_group(with_context_parallel=True, partial_data_parallel=False)
            selected = getattr(pg_collection, 'dp_cp_gtp_remat', None) or getattr(pg_collection, 'dp_cp', None)
            if (not dist.is_initialized() or dist.get_world_size() != 16 or dist.get_backend(group) != 'nccl'
                    or group is not expected or group is not selected
                    or dist.get_process_group_ranks(group) != list(range(16))
                    or num_tokens.dtype != self.torch.int32 or num_tokens.numel() != 1
                    or num_tokens.device.type != 'cuda'):
                raise RuntimeError('token reclaim reduction identity rejected')
            t = time.monotonic_ns(); cuda.synchronize(); record['sync_before_ns'] = time.monotonic_ns() - t
            record['before'] = self.snapshot()
            t = time.monotonic_ns(); cuda.empty_cache(); record['empty_cache_ns'] = time.monotonic_ns() - t
            record['after_cache'] = self.snapshot()
            t = time.monotonic_ns(); result = dist.all_reduce(num_tokens, group=group); cuda.synchronize()
            record['all_reduce_and_sync_ns'] = time.monotonic_ns() - t
            record['after_collective'] = self.snapshot(); record['status'] = 'PASS'
            return result
        except BaseException as exc:
            record['status'], record['error_type'] = 'FAIL', type(exc).__name__
            try:
                from tools.flash_next_stage4_safe_diagnostics import write_private_traceback
                write_private_traceback(exc, 'collective')
            except Exception:
                pass
            raise
        finally:
            record['elapsed_before_record_write_ns'] = time.monotonic_ns() - started
            write_started = time.monotonic_ns()
            self._write(record)
            finished = time.monotonic_ns()
            self.measurements.append({'step': self.count, 'boundary_through_record_write_ns': finished-started,
                                      'record_write_ns': finished-write_started})
            if record['status'] == 'PASS': self.successes += 1

    def close(self):
        try:
            self._write({'type': 'TIMING_TRAILER', 'status': 'COMPLETE' if self.count == self.successes == self.steps else 'INCOMPLETE',
                         'rank': self.rank, 'expected_steps': self.steps, 'records': self.measurements,
                         'scope': 'through each per-step record write; final trailer and return bookkeeping excluded',
                         'mfu_wallclock': 'full research bridge interval includes boundary, record writes and bookkeeping'})
        finally:
            os.close(self.fd)


@contextmanager
def token_reclaim_scope(training, *, diagnostic, variant, steps, torch_api, rank, finalizer_module=None):
    """Install only inside the explicitly enabled no-save rank runner."""
    boundary = Boundary(diagnostic=diagnostic, variant=variant, steps=steps, torch_api=torch_api, rank=rank)
    original_finalizer = training.finalize_model_grads
    original_step = training.train_step
    try:
        module = finalizer_module or importlib.import_module('megatron.core.distributed.finalize_model_grads')
        if original_finalizer is not module.finalize_model_grads or getattr(original_step, '_flash_token_reclaim', False):
            raise RuntimeError('token reclaim original finalizer identity rejected')
        candidate = isolated_function(module, boundary)
        @functools.wraps(original_step)
        def checked_step(*args, **kwargs):
            config = kwargs.get('config') if 'config' in kwargs else (args[5] if len(args) > 5 else None)
            if getattr(config, 'finalize_model_grads_func', None) is not candidate:
                raise RuntimeError('token reclaim finalizer is not bound to training config')
            return original_step(*args, **kwargs)
        checked_step._flash_token_reclaim = True
        training.finalize_model_grads, training.train_step = candidate, checked_step
        try:
            yield boundary
            if boundary.count != steps or boundary.successes != steps:
                raise RuntimeError('token reclaim boundary count does not match completed steps')
        finally:
            changed = training.finalize_model_grads is not candidate or training.train_step is not checked_step
            training.finalize_model_grads, training.train_step = original_finalizer, original_step
            if changed: raise RuntimeError('token reclaim hooks changed before uninstall')
    finally:
        boundary.close()
