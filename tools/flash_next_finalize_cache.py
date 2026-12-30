"""Explicit diagnostic only: synchronized observe/release before grad finalize.

Not imported by production training. See FLASH_NEXT_FINALIZE_CACHE.md.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

SCHEDULE_SHA = '0a20eef69c78263eedf06369363da4bb1ae6755a37ac06e3f83d5a20c5649a11'
TRAINING_SHA = 'a3940269db406d0aaf9295752a0e8470dd7e1e47c70581852d105f5475b9ca39'
STATS = ('allocated_bytes.all.current', 'reserved_bytes.all.current',
         'active_bytes.all.current', 'inactive_split_bytes.all.current',
         'num_alloc_retries', 'num_ooms')


class Guard:
    def __init__(self, mode, expected_sequence, rank, output, sync, read_stats, read_nvml,
                 empty_cache, clock=time.monotonic_ns):
        if mode not in ('observe', 'release') or type(expected_sequence) is not int or expected_sequence < 1:
            raise ValueError('invalid diagnostic mode or sequence')
        self.mode, self.sequence, self.rank = mode, expected_sequence, rank
        self.sync, self.read_stats, self.read_nvml, self.empty_cache, self.clock = (
            sync, read_stats, read_nvml, empty_cache, clock)
        self.output = Path(output)
        with self.output.open('x'):
            pass
        self.expected = None
        self.completed = 0
        self.finalized = False
        self.events = 0

    def snapshot(self):
        raw = self.read_stats()
        if any(type(raw.get(k)) is not int or raw[k] < 0 for k in STATS):
            raise RuntimeError('incomplete allocator counters')
        nvml = self.read_nvml()
        if (not isinstance(nvml, dict) or set(nvml) != {'free', 'used', 'total'}
            or any(type(x) is not int or x < 0 for x in nvml.values())
            or nvml['total'] == 0 or nvml['free'] + nvml['used'] > nvml['total']):
            raise RuntimeError('invalid NVML measurement')
        return {'allocator': {k: raw[k] for k in STATS}, 'nvml_bytes': nvml}

    def write(self, record):
        with self.output.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
            stream.flush()

    def schedule(self, original, get_model_config, wrapped_finalize):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if args or self.expected is not None or kwargs.get('forward_only', False):
                raise RuntimeError('unsupported or reentrant schedule')
            ga = kwargs.get('num_microbatches')
            model = kwargs.get('model')
            if isinstance(model, list):
                if len(model) != 1:
                    raise RuntimeError('requires one non-pipeline model')
                model = model[0]
            cfg = get_model_config(model)
            if (type(ga) is not int or ga not in (1, 2, 4)
                or kwargs.get('seq_length') != self.sequence or kwargs.get('micro_batch_size') != 1
                or cfg.finalize_model_grads_func is not wrapped_finalize
                or getattr(cfg, 'overlap_moe_expert_parallel_comm', False)):
                raise RuntimeError('unsupported schedule geometry or finalize binding')
            self.expected, self.completed, self.finalized = ga, 0, False
            try:
                result = original(**kwargs)
                if self.completed != ga or not self.finalized:
                    raise RuntimeError('schedule returned without expected backward/finalize')
                return result
            finally:
                self.expected = None
        return wrapped

    def backward(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if self.expected is None or self.finalized or self.completed >= self.expected:
                raise RuntimeError('unexpected backward call')
            result = original(*args, **kwargs)
            self.completed += 1
            return result
        return wrapped

    def finalize(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if self.expected is None or self.finalized or self.completed != self.expected:
                raise RuntimeError('finalize before all expected microbatch backwards')
            self.finalized = True
            # Both modes use identical synchronization/measurement. These timings
            # are diagnostic host elapsed times, not unperturbed production times.
            t0 = self.clock()
            self.sync()
            t1 = self.clock()
            before = self.snapshot()
            t2 = self.clock()
            if self.mode == 'release':
                self.empty_cache()
            self.sync()
            t3 = self.clock()
            after = self.snapshot()
            t4 = self.clock()
            self.events += 1
            self.write({'rank': self.rank, 'event': self.events, 'mode': self.mode,
                        'microbatches': self.expected, 'before': before, 'after': after,
                        'pre_sync_ns': t1 - t0, 'before_snapshot_ns': t2 - t1,
                        'action_and_post_sync_ns': t3 - t2, 'after_snapshot_ns': t4 - t3})
            return original(*args, **kwargs)
        return wrapped


def install(guard, training, schedules):
    original_finalize = training.finalize_model_grads
    original_backward = schedules.backward_step
    original_schedule = schedules.forward_backward_no_pipelining
    original_selector = training._get_forward_backward_func
    if not all(callable(v) for v in (original_finalize, original_backward, original_schedule, original_selector)):
        raise RuntimeError('missing pinned schedule entry points')
    finalized = guard.finalize(original_finalize)
    scheduled = guard.schedule(original_schedule, schedules.get_model_config, finalized)
    @functools.wraps(original_selector)
    def select(*args, **kwargs):
        selected = original_selector(*args, **kwargs)
        if selected is not scheduled:
            raise RuntimeError('selected an unsupported forward/backward schedule')
        return selected
    changes = [(training, 'finalize_model_grads', finalized),
               (training, '_get_forward_backward_func', select),
               (schedules, 'backward_step', guard.backward(original_backward)),
               (schedules, 'forward_backward_no_pipelining', scheduled)]
    installed = []
    try:
        for owner, name, value in changes:
            original = getattr(owner, name)
            if getattr(original, '_flash_finalize_cache', False):
                raise RuntimeError('already installed')
            value._flash_finalize_cache = True
            setattr(owner, name, value)
            installed.append((owner, name, original))
    except BaseException:
        for owner, name, original in reversed(installed):
            setattr(owner, name, original)
        raise
    def uninstall():
        for owner, name, original in reversed(installed):
            setattr(owner, name, original)
    return uninstall


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    args = sys.argv[1:]
    flags = ('--out', '--stop-after-step', '--memory-diagnostic', '--no-checkpoint',
             '--diagnostic-local-output')
    if any(args.count(flag) != 1 for flag in flags) or '--resume' in args:
        raise ValueError('requires fresh no-save local memory diagnostic arguments')
    mode = os.environ['FLASH_FINALIZE_CACHE_MODE']
    if mode not in ('observe', 'release'):
        raise ValueError('invalid cache mode')
    sequence, rank, world = (int(os.environ[name]) for name in
                             ('FLASH_FINALIZE_CACHE_SEQUENCE', 'RANK', 'WORLD_SIZE'))
    if world not in (2, 16) or not 0 <= rank < world or (world == 16 and sequence != 4096):
        raise ValueError('requires WORLD16 sequence4096 or WORLD2 diagnostic')
    directory = Path(os.environ['FLASH_FINALIZE_CACHE_OUTPUT']).resolve(strict=True)
    if not directory.is_dir() or not directory.is_relative_to(Path('/tmp').resolve()):
        raise ValueError('output must be existing node-local /tmp directory')
    if sha(__file__) != os.environ['FLASH_FINALIZE_CACHE_SHA256']:
        raise ValueError('diagnostic source hash mismatch')
    import torch
    import pynvml
    training = importlib.import_module('megatron.training.training')
    schedules = importlib.import_module('megatron.core.pipeline_parallel.schedules')
    if sha(training.__file__) != TRAINING_SHA or sha(schedules.__file__) != SCHEDULE_SHA:
        raise ValueError('pinned Megatron source hash mismatch')
    device = torch.cuda.current_device()
    cuda_uuid = str(torch.cuda.get_device_properties(device).uuid)
    if not cuda_uuid.startswith('GPU-'):
        raise ValueError('CUDA device UUID unavailable or MIG is unsupported')
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(cuda_uuid.encode('ascii'))
    nvml_uuid = pynvml.nvmlDeviceGetUUID(handle)
    if isinstance(nvml_uuid, bytes):
        nvml_uuid = nvml_uuid.decode('ascii')
    if nvml_uuid != cuda_uuid:
        raise ValueError('CUDA and NVML UUID differ')
    def nvml_read():
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {'free': int(info.free), 'used': int(info.used), 'total': int(info.total)}
    guard = Guard(mode, sequence, rank, directory / f'rank_{rank:05d}.jsonl',
                  lambda: torch.cuda.synchronize(device), lambda: torch.cuda.memory_stats(device),
                  nvml_read, torch.cuda.empty_cache)
    uninstall = install(guard, training, schedules)
    try:
        from qwen_sft.train import main as train_main
        train_main()
    finally:
        uninstall()
        pynvml.nvmlShutdown()


if __name__ == '__main__':
    main()
