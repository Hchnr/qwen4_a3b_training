"""First-step, opt-in, rank-local CUDA allocator diagnostics.

This separate launcher is NEVER imported by the normal training entry point.
It records host-time allocator counters, not individual allocations or GPU time.
See tests/experimental/FLASH_NEXT_ALLOCATOR_PHASES.md before launching.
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

FIELDS = (
    'allocated_bytes.all.current', 'allocated_bytes.all.peak',
    'reserved_bytes.all.current', 'reserved_bytes.all.peak',
    'active_bytes.all.current', 'inactive_split_bytes.all.current',
    'num_alloc_retries', 'num_ooms',
)
MAX_PER_PHASE = 32
MAX_RECORDS = 256


class Recorder:
    def __init__(self, path, rank, stats_fn, *, oom_type, clock=time.monotonic_ns):
        self.rank, self.stats_fn, self.oom_type, self.clock = rank, stats_fn, oom_type, clock
        self.path = Path(path)
        # Fresh exclusive rank-local log. Never append to previous attempts.
        with self.path.open('x', encoding='utf-8'):
            pass
        self.active = False
        self.counts = {}
        self.records = 0
        self.io_failed = False

    def sample(self, phase, event='enter', error_type=None):
        if not self.active or self.io_failed:
            return
        key = (phase, event)
        self.counts[key] = self.counts.get(key, 0) + 1
        # Exception records have a separate limit and remain available if normal
        # sampling reaches its cap. Every record is flushed immediately.
        if self.counts[key] > MAX_PER_PHASE or (self.records >= MAX_RECORDS and event != 'exception'):
            return
        record = {'schema': 1, 'rank': self.rank, 'phase': phase, 'event': event,
                  'wall_time_ns': time.time_ns(), 'monotonic_ns': self.clock()}
        if error_type is not None:
            record['exception_type'] = error_type
        try:
            raw = self.stats_fn()
            record['stats'] = {key: raw[key] for key in FIELDS
                               if key in raw and type(raw[key]) is int and raw[key] >= 0}
            del raw
        except Exception as exc:
            # Telemetry errors must not obscure the original training failure.
            record['stats_error_type'] = type(exc).__name__
        try:
            with self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
                f.flush()
            self.records += 1
        except Exception:
            # Missing/partial evidence must invalidate the diagnostic; do not
            # change a training success or mask the exception under diagnosis.
            self.io_failed = True

    def stage(self, name, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            self.sample(name)
            try:
                # No post-return sampling: it would retain returned tensors
                # while the telemetry writes to disk.
                return original(*args, **kwargs)
            except BaseException as exc:
                self.sample(name, 'exception',
                            'torch_cuda_out_of_memory' if isinstance(exc, self.oom_type)
                            else type(exc).__name__)
                raise
        return wrapped

    def train_step(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            iteration = kwargs.get('iteration')
            if type(iteration) is not int:
                raise RuntimeError('allocator diagnostic requires the pinned integer iteration keyword')
            if iteration != 0:
                return original(*args, **kwargs)
            self.active = True
            self.sample('train_step')
            try:
                return original(*args, **kwargs)
            except BaseException as exc:
                self.sample('train_step', 'exception',
                            'torch_cuda_out_of_memory' if isinstance(exc, self.oom_type)
                            else type(exc).__name__)
                self.active = False
                raise
        return wrapped

    def callback(self, original):
        @functools.wraps(original)
        def wrapped(manager, event_name, *args, **kwargs):
            if event_name == 'on_train_step_end' and self.active:
                self.sample('callback_step_end')
                self.active = False
            return original(manager, event_name, *args, **kwargs)
        return wrapped


def install(recorder, modules):
    """Install pinned callable entry hooks; undo all changes on any error."""
    targets = [
        (modules['training'], 'train_step', recorder.train_step),
        (modules['callbacks'].CallbackManager, 'trigger', recorder.callback),
        (modules['training'], 'finalize_model_grads', lambda f: recorder.stage('finalize_model_grads', f)),
        (modules['schedules'], 'forward_step', lambda f: recorder.stage('forward', f)),
        (modules['schedules'], 'backward_step', lambda f: recorder.stage('backward', f)),
        (modules['qsa'], 'qsa_core_with_aux', lambda f: recorder.stage('qsa_core_and_kl', f)),
        (modules['optimizer'].MixedPrecisionOptimizer, 'step', lambda f: recorder.stage('optimizer_mixed', f)),
        (modules['optimizer'].ChainedOptimizer, 'step', lambda f: recorder.stage('optimizer_chained', f)),
        (modules['bucketed'].BucketedCPUShardAdamW, 'step', lambda f: recorder.stage('cpu_adam_bucket', f)),
        (modules['group'].FsdpParameterGroup, 'unshard_parameters', lambda f: recorder.stage('fsdp_unshard', f)),
        (modules['group'].FsdpParameterGroup, 'wait_for_unshard', lambda f: recorder.stage('fsdp_unshard_wait', f)),
        (modules['group'].FsdpParameterGroup, 'reduce_inner_gradients', lambda f: recorder.stage('fsdp_inner_reduce', f)),
        (modules['group'].FsdpParameterGroup, 'reduce_outer_gradients', lambda f: recorder.stage('fsdp_outer_reduce', f)),
        (modules['context'].FsdpContext, 'finish_grad_sync', lambda f: recorder.stage('fsdp_finish_grad_sync', f)),
    ]
    installed = []
    try:
        for owner, name, factory in targets:
            original = getattr(owner, name)
            if not callable(original) or getattr(original, '_flash_allocator_phases', False):
                raise RuntimeError(f'cannot instrument {name}')
            wrapper = factory(original)
            wrapper._flash_allocator_phases = True
            setattr(owner, name, wrapper)
            installed.append((owner, name, original))
    except BaseException:
        for owner, name, original in reversed(installed):
            setattr(owner, name, original)
        raise
    def uninstall():
        for owner, name, original in reversed(installed):
            setattr(owner, name, original)
    return uninstall


def main():
    # This explicit opt-in launcher refuses checkpointed, resumed and nonlocal
    # diagnostics. The external launcher must additionally bind this file hash
    # and all settings across WORLD before any node starts.
    arguments = sys.argv[1:]
    flags = ('--out', '--stop-after-step', '--memory-diagnostic', '--no-checkpoint',
             '--diagnostic-local-output')
    if any(arguments.count(flag) != 1 for flag in flags) or '--resume' in arguments:
        raise ValueError('requires explicit fresh no-save local memory diagnostic arguments')
    directory = Path(os.environ['FLASH_ALLOC_PHASE_OUTPUT']).resolve(strict=True)
    if not directory.is_dir() or not directory.is_relative_to(Path('/tmp').resolve()):
        raise ValueError('FLASH_ALLOC_PHASE_OUTPUT must be an existing node-local /tmp directory')
    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    if not 0 <= rank < world:
        raise ValueError('invalid rank/world geometry')
    expected_sha = os.environ['FLASH_ALLOC_PHASE_SHA256']
    actual_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError('allocator diagnostic source hash mismatch')
    import torch
    names = {
        'training': 'megatron.training.training', 'callbacks': 'megatron.training.callbacks',
        'schedules': 'megatron.core.pipeline_parallel.schedules',
        'qsa': 'qwen_sft.megatron.flash_next.qsa_attention',
        'optimizer': 'megatron.core.optimizer.optimizer',
        'bucketed': 'qwen_sft.megatron.flash_next.bucketed_cpu_adamw',
        'group': 'megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group',
        'context': 'megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.context',
    }
    modules = {key: importlib.import_module(name) for key, name in names.items()}
    recorder = Recorder(directory / f'rank_{rank:05d}.jsonl', rank,
                        lambda: torch.cuda.memory_stats(torch.cuda.current_device()),
                        oom_type=torch.cuda.OutOfMemoryError)
    uninstall = install(recorder, modules)
    try:
        from qwen_sft.train import main as train_main
        train_main()
    finally:
        uninstall()


if __name__ == '__main__':
    main()
