"""Opt-in host timing and NVTX ranges for a Flash-Next diagnostic run.

Run under torchrun *instead of* ``-m qwen_sft.train``, preserving its arguments:

  FLASH_PERF_OUTPUT=/tmp/<unique-per-node-dir> FLASH_PERF_FIRST=9 \\
  FLASH_PERF_LAST=10 python -m torch.distributed.run ... \\
  tools/flash_next_perf_probe.py --config ... <normal training arguments>

FIRST and LAST select the inclusive, zero-based Megatron train_step iteration
argument.  Results are per-rank and node-local.  This is a diagnostic wrapper,
not a training recipe or a source of GPU execution times: asynchronous calls
record host enqueue/wait time. Nested stages overlap and must not be summed.
Set FLASH_PERF_NVTX=1 only when collecting a CUDA/NCCL-capable profiler trace.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import threading
import time


def validate_completed_run(boundary, final_step, output, rank, session, check_candidate):
    if boundary.steps != final_step:
        raise RuntimeError('allocator boundary call count differs from completed steps')
    if final_step == 60 and rank == 0:
        check_candidate(Path(output) / 'flash_mfu_window' / session / 'candidate.json', session)


def invoke_and_validate(function, validate):
    try:
        result = function()
    except SystemExit as exc:
        if exc.code is None or (type(exc.code) is int and exc.code == 0):
            validate()
        raise
    validate()
    return result


class Recorder:
    def __init__(self, first, last, rank, output, *, nvtx=None, clock=time.perf_counter_ns, probe_sha256=None):
        if not (0 <= first <= last) or rank < 0:
            raise ValueError('invalid iteration window or rank')
        self.first, self.last, self.rank = first, last, rank
        self.output, self.nvtx, self.clock = Path(output), nvtx, clock
        self.probe_sha256 = probe_sha256
        self._lock = threading.Lock()
        self._active = None
        self._previous_callback_start = None
        self._previous_callback_iteration = None

    def stage(self, name, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            # Atomic reference read under the GIL. It is okay for a late hook
            # to be discarded after the owning step closes.
            active = self._active
            if active is None:
                return function(*args, **kwargs)
            if self.nvtx is not None:
                self.nvtx.range_push('flash.' + name)
            start = self.clock()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = self.clock() - start
                if self.nvtx is not None:
                    self.nvtx.range_pop()
                with self._lock:
                    if self._active is active:
                        stats = active['stages'].setdefault(name, {'calls': 0, 'host_ns': 0})
                        stats['calls'] += 1
                        stats['host_ns'] += elapsed
        return wrapped

    def _finish(self, record, status, exception=None):
        record['status'] = status
        if exception is not None:
            record['exception_type'] = type(exception).__name__
        record['callback_window_host_ns'] = self.clock() - record.pop('_callback_start_ns')
        with self._lock:
            self._active = None
        with self.output.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, sort_keys=True) + '\n')
            f.flush()

    def callback(self, function):
        @functools.wraps(function)
        def wrapped(manager, event_name, *args, **kwargs):
            if event_name == 'on_train_step_start':
                now = self.clock()
                iteration = manager.callback_context.train_state.iteration
                if type(iteration) is not int:
                    raise RuntimeError('expected integer callback train_state.iteration')
                previous, previous_iteration = self._previous_callback_start, self._previous_callback_iteration
                self._previous_callback_start, self._previous_callback_iteration = now, iteration
                if not self.first <= iteration <= self.last:
                    return function(manager, event_name, *args, **kwargs)
                record = {'schema': 1, 'rank': self.rank, 'iteration_arg': iteration,
                          'clock': 'perf_counter_ns', 'stages': {}, 'status': 'running',
                          'probe_sha256': self.probe_sha256, '_callback_start_ns': now,
                          'previous_callback_iteration': previous_iteration,
                          'since_previous_callback_start_ns': None if previous is None else now - previous,
                          'semantics': 'host elapsed; nested; GPU work may be asynchronous'}
                with self._lock:
                    if self._active is not None:
                        raise RuntimeError('overlapping training callback windows')
                    self._active = record
                try:
                    return self.stage('callback_start', function)(manager, event_name, *args, **kwargs)
                except BaseException as exc:
                    self._finish(record, 'raised', exc)
                    raise
            if event_name == 'on_train_step_end':
                record = self._active
                if record is None:
                    return function(manager, event_name, *args, **kwargs)
                try:
                    result = self.stage('callback_end', function)(manager, event_name, *args, **kwargs)
                except BaseException as exc:
                    self._finish(record, 'raised', exc)
                    raise
                self._finish(record, 'returned' if record.get('train_step_returned') else 'missing_train_step')
                return result
            return function(manager, event_name, *args, **kwargs)
        return wrapped

    def step(self, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            # Pinned train loop passes iteration by keyword. Reject any change
            # in this contract rather than attributing the wrong iteration.
            iteration = kwargs.get('iteration')
            if type(iteration) is not int:
                raise RuntimeError('expected integer train_step iteration keyword')
            if not self.first <= iteration <= self.last:
                return function(*args, **kwargs)
            record = self._active
            if record is None or record['iteration_arg'] != iteration:
                raise RuntimeError('train_step is outside its matching callback window')
            start = self.clock()
            if self.nvtx is not None:
                self.nvtx.range_push('flash.train_step')
            try:
                result = function(*args, **kwargs)
                record['train_step_returned'] = True
                return result
            except BaseException as exc:
                record['train_step_exception_type'] = type(exc).__name__
                raise
            finally:
                record['train_step_host_ns'] = self.clock() - start
                if self.nvtx is not None:
                    self.nvtx.range_pop()
                if 'train_step_exception_type' in record:
                    self._finish(record, 'raised')
        return wrapped


def _patch(owner, attribute, wrapper, installed):
    original = getattr(owner, attribute)
    if not callable(original) or getattr(original, '_flash_perf_probe', False):
        raise RuntimeError(f'cannot instrument {owner!r}.{attribute}')
    replacement = wrapper(original)
    replacement._flash_perf_probe = True
    setattr(owner, attribute, replacement)
    installed.append((owner, attribute, original))


def install(recorder, modules):
    """Patch the known pinned entry points; return a function to undo patches."""
    installed = []
    targets = [
        (modules['training'], 'train_step', recorder.step),
        (modules['callbacks'].CallbackManager, 'trigger', recorder.callback),
        (modules['schedules'], 'forward_step', lambda f: recorder.stage('forward', f)),
        (modules['schedules'], 'backward_step', lambda f: recorder.stage('backward', f)),
        (modules['qsa_attention'], 'qsa_core_with_aux', lambda f: recorder.stage('qsa_core_and_kl', f)),
        (modules['optimizer'].MixedPrecisionOptimizer, 'step',
         lambda f: recorder.stage('optimizer_mixed_precision', f)),
        (modules['optimizer'].ChainedOptimizer, 'step',
         lambda f: recorder.stage('optimizer_chained', f)),
        (modules['bucketed'].BucketedCPUShardAdamW, 'step', lambda f: recorder.stage('cpu_adam_bucket', f)),
        (modules['group'].FsdpParameterGroup, 'unshard_parameters',
         lambda f: recorder.stage('fsdp_unshard_dispatch', f)),
        (modules['group'].FsdpParameterGroup, 'wait_for_unshard',
         lambda f: recorder.stage('fsdp_unshard_stream_wait_enqueue', f)),
        (modules['group'].FsdpParameterGroup, 'reduce_inner_gradients',
         lambda f: recorder.stage('fsdp_inner_reduce_dispatch', f)),
        (modules['group'].FsdpParameterGroup, 'reduce_outer_gradients',
         lambda f: recorder.stage('fsdp_outer_reduce_dispatch', f)),
        (modules['context'].FsdpContext, 'finish_grad_sync',
         lambda f: recorder.stage('fsdp_finish_grad_sync_enqueue', f)),
    ]
    try:
        for owner, attribute, wrapper in targets:
            _patch(owner, attribute, wrapper, installed)
    except BaseException:
        for owner, attribute, original in reversed(installed):
            setattr(owner, attribute, original)
        raise
    def uninstall():
        for owner, attribute, original in reversed(installed):
            setattr(owner, attribute, original)
    return uninstall


def main():
    directory = Path(os.environ['FLASH_PERF_OUTPUT'])
    first = int(os.environ['FLASH_PERF_FIRST'])
    last = int(os.environ['FLASH_PERF_LAST'])
    rank = int(os.environ['RANK'])
    if not directory.is_absolute() or not directory.is_dir():
        raise ValueError('FLASH_PERF_OUTPUT must be an existing absolute node-local directory')
    path = directory / f'rank_{rank:05d}.jsonl'
    # Never append a new run onto stale evidence from another invocation.
    with path.open('x', encoding='utf-8'):
        pass
    nvtx_mode = os.environ.get('FLASH_PERF_NVTX', '0')
    if nvtx_mode not in ('0', '1'):
        raise ValueError('FLASH_PERF_NVTX must be 0 or 1')
    nvtx = None
    if nvtx_mode == '1':
        import torch
        nvtx = torch.cuda.nvtx
    names = {
        'training': 'megatron.training.training',
        'callbacks': 'megatron.training.callbacks',
        'schedules': 'megatron.core.pipeline_parallel.schedules',
        'qsa_attention': 'qwen_sft.megatron.flash_next.qsa_attention',
        'bucketed': 'qwen_sft.megatron.flash_next.bucketed_cpu_adamw',
        'optimizer': 'megatron.core.optimizer.optimizer',
        'group': 'megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group',
        'context': 'megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.context',
    }
    modules = {key: importlib.import_module(name) for key, name in names.items()}
    recorder = Recorder(first, last, rank, path, nvtx=nvtx,
                        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    uninstall = install(recorder, modules)
    from allocator_boundary import Boundary
    from allocator_patch_pinned import isolated_function
    import torch
    boundary_mode = os.environ.get('FLASH_ALLOCATOR_BOUNDARY_MODE')
    if boundary_mode != 'reclaim' or os.environ.get('QWEN_FLASH_HEAD_RECOMPUTE') != '1' or os.environ.get('QWEN_FLASH_CE_CHUNK_TOKENS') != '64':
        raise ValueError('guarded allocator diagnostic requires head recompute, CE64 and explicit mode')
    arguments = sys.argv[1:]
    if (any(arguments.count(flag) != 1 for flag in ('--out', '--stop-after-step', '--memory-diagnostic', '--no-checkpoint', '--diagnostic-local-output')) or '--resume' in arguments):
        raise ValueError('allocator diagnostic requires fresh node-local no-save arguments')
    final_step = int(arguments[arguments.index('--stop-after-step') + 1])
    from flash_next_ga2_window import check_mode, check_candidate
    session = os.environ.get('QWEN_FLASH_B759_SESSION')
    check_mode(final_step, os.environ, session)
    boundary = Boundary(mode=boundary_mode, rank=rank, out=os.environ['FLASH_ALLOCATOR_OUTPUT'],
                        torch_api=torch, diagnostic=True, local_output=True, no_save=True, ce_rows=64)
    pinned = importlib.import_module('megatron.core.distributed.finalize_model_grads')
    training_module = modules['training']
    original_finalize = training_module.finalize_model_grads
    training_module.finalize_model_grads = isolated_function(pinned, boundary)
    expected_finalize = training_module.finalize_model_grads
    original_train_step = training_module.train_step
    def checked_train_step(*args, **kwargs):
        config = kwargs.get('config') if 'config' in kwargs else args[5]
        if getattr(config, 'finalize_model_grads_func', None) is not expected_finalize:
            raise RuntimeError('allocator boundary finalizer was not installed on the actual model config')
        return original_train_step(*args, **kwargs)
    training_module.train_step = checked_train_step
    try:
        from qwen_sft.train import main as train_main
        mode = os.environ.get('FLASH_PERF_TEARDOWN', '0')
        if mode not in ('0', '1'):
            raise ValueError('FLASH_PERF_TEARDOWN must be 0 or 1')
        if mode == '1':
            from flash_next_teardown_guard import run_and_mark, start_rank
            arguments = sys.argv[1:]
            if (any(arguments.count(flag) != 1 for flag in
                    ('--out', '--stop-after-step', '--memory-diagnostic', '--no-checkpoint',
                     '--diagnostic-local-output')) or '--resume' in arguments):
                raise ValueError('teardown grace requires explicit fresh no-save local diagnostic arguments')
            if final_step not in (12, 60):
                raise ValueError('teardown grace is restricted to the 12- or 60-step diagnostic')
            output = Path(arguments[arguments.index('--out') + 1])
            completion = directory / 'teardown'
            if not output.is_absolute() or not output.is_relative_to('/tmp') or not completion.is_dir():
                raise ValueError('teardown evidence must be in existing node-local /tmp directories')
            info = completion.stat()
            if completion.is_symlink() or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError('teardown marker directory must be private and owned by this user')
            identity = start_rank(completion, rank, int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE']))
            trace = output / 'trace' / f'dp_rank_{rank:05d}.jsonl'
            def train_with_boundary_check():
                return invoke_and_validate(train_main, lambda: validate_completed_run(
                    boundary, final_step, output, rank, session, check_candidate))
            run_and_mark(train_with_boundary_check, completion, identity, trace, final_step)
        else:
            train_main()
    finally:
        training_module.train_step = original_train_step
        training_module.finalize_model_grads = original_finalize
        boundary.close()
        uninstall()


if __name__ == '__main__':
    main()
