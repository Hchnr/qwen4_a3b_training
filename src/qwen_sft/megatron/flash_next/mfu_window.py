"""Opt-in coordinator-bracketed timing for a steady-step window.

The diagnostic integration surrounds the existing step callback and closes
the interval at the following step's start. It publishes only a provisional
candidate after all train-end callbacks, which must be checked against both
launcher exits and all rank traces. No timing record by itself establishes MFU.
"""
from collections.abc import Callable
import time


class CoordinatorWindow:
    def __init__(self, *, rank: int, world_size: int, first: int, last: int,
                 sync: Callable, barrier: Callable, clock: Callable = time.monotonic_ns):
        for name, value, minimum in (('rank', rank, 0), ('world_size', world_size, 1),
                                     ('first', first, 1), ('last', last, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f'invalid {name}')
        if rank >= world_size or last - first + 1 < 50:
            raise ValueError('invalid rank or fewer than 50 iterations')
        if not all(callable(x) for x in (sync, barrier, clock)):
            raise TypeError('sync, barrier and clock must be callable')
        self.rank, self.world_size, self.first, self.last = rank, world_size, first, last
        self.sync, self.barrier, self.clock = sync, barrier, clock
        self.next_iteration = first
        self.pending = None
        self.start_ns = None
        self.finished = False

    def begin_step(self, iteration):
        if type(iteration) is not int:
            raise ValueError('iteration must be an integer')
        if iteration < self.first or iteration > self.last:
            if self.pending is not None or (iteration > self.last and not self.finished):
                raise RuntimeError('measurement window has an unfinished step')
            return
        if self.pending is not None or iteration != self.next_iteration or self.finished:
            raise RuntimeError('duplicate, missing or out-of-order step start')
        if iteration == self.first:
            self.sync()
            if self.rank == 0:
                self.start_ns = self.clock()
                if type(self.start_ns) is not int or self.start_ns < 0:
                    raise ValueError('clock must return nonnegative integer nanoseconds')
            self.barrier()
        self.pending = iteration

    def end_step(self, iteration, *, successful):
        if type(iteration) is not int or type(successful) is not bool:
            raise ValueError('invalid iteration or success status')
        if iteration < self.first or iteration > self.last:
            if self.pending is not None or (iteration > self.last and not self.finished):
                raise RuntimeError('measurement window has an unfinished step')
            return None
        if iteration != self.pending or not successful:
            raise RuntimeError('measurement requires a complete successful update')
        self.pending = None
        self.next_iteration += 1
        if iteration != self.last:
            return None
        self.sync()
        self.barrier()
        self.finished = True
        if self.rank != 0:
            return None
        end = self.clock()
        if type(end) is not int or end <= self.start_ns:
            raise ValueError('invalid monotonic timing interval')
        return {'timing_scope': 'coordinator_monotonic_encloses_all_ranks_and_updates',
                'coordinator_start_ns': self.start_ns, 'coordinator_end_ns': end,
                'world_size': self.world_size, 'first_iteration': self.first,
                'last_iteration': self.last, 'completed_updates_per_rank': self.last - self.first + 1,
                'status': 'REQUIRES_BINDING_TO_COMMITTED_RANK_TRACES'}


class DistributedCoordinatorWindow:
    """Opt-in WORLD timing with rank agreement and one-shot result directory.

    Group failures or incomplete execution produce no ``result.json``. A
    failed/aborted attempt reserves its output directory forever: a restart
    must use a new path and a new measurement. This is not authentication;
    immutable run/config hashes and rank traces still need external validation.
    """
    def __init__(self, *, first, last, output, session, sync, group=None, defer_close=False,
                 defer_publication=False):
        import os
        import torch.distributed as dist
        from pathlib import Path

        if not dist.is_initialized():
            raise RuntimeError('distributed process group must be initialized')
        if group is not None and group is not dist.group.WORLD:
            raise ValueError('timing group must be WORLD')
        if not isinstance(session, str) or not session.strip():
            raise ValueError('session must be a nonempty run-unique string')
        if type(defer_close) is not bool or type(defer_publication) is not bool:
            raise ValueError('defer_close and defer_publication must be boolean')
        if defer_publication and not defer_close:
            raise ValueError('diagnostic publication requires next-step closure')
        self.dist, self.group = dist, group
        self.rank, self.world_size = dist.get_rank(group), dist.get_world_size(group)
        self.output, self.session, self.pid = Path(output), session, os.getpid()
        self._prepared = False
        self._defer_close = defer_close
        self._defer_publication = defer_publication
        self._closed = False
        self._candidate = None
        self._finalized = False
        self._last_committed = False
        self._timer = CoordinatorWindow(rank=self.rank, world_size=self.world_size, first=first, last=last,
                                        sync=sync, barrier=lambda: dist.barrier(group=group))

    def _prepare(self):
        import json
        import os
        metadata = {'session': self.session, 'first': self._timer.first, 'last': self._timer.last,
                    'world_size': self.world_size, 'rank': self.rank}
        gathered = [None] * self.world_size
        self.dist.all_gather_object(gathered, metadata, group=self.group)
        expected = {'session': self.session, 'first': self._timer.first, 'last': self._timer.last,
                    'world_size': self.world_size}
        if ({item.get('rank') for item in gathered} != set(range(self.world_size))
                or any({k: item.get(k) for k in expected} != expected for item in gathered)):
            raise RuntimeError('ranks disagree on the timing window')
        state = [None]
        if self.rank == 0:
            try:
                self.output.parent.mkdir(parents=True, exist_ok=True)
                self.output.mkdir()  # Exclusive: existing failed or completed attempts cannot be reused.
                claim = self.output / 'claim.json'
                with claim.open('x', encoding='utf-8') as stream:
                    json.dump({'status': 'STARTED_NOT_A_RESULT', **metadata}, stream, allow_nan=False)
                    stream.write('\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                state[0] = {'ok': True}
            except Exception as exc:
                state[0] = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        self.dist.broadcast_object_list(state, src=0, group=self.group)
        if not state[0]['ok']:
            raise RuntimeError(f'cannot reserve one-shot measurement: {state[0]["error"]}')
        self._prepared = True

    def _check_process(self):
        import os
        if os.getpid() != self.pid:
            raise RuntimeError('measurement cannot be reused in another process')

    def begin_step(self, iteration):
        self._check_process()
        if self._defer_close and iteration == self._timer.last + 1:
            if not self._last_committed:
                raise RuntimeError('last update did not commit')
            self._last_committed = False
            result = self._timer.end_step(self._timer.last, successful=True)
            if self._defer_publication:
                self._closed, self._candidate = True, result
                return None
            return self._publish(result)
        if iteration == self._timer.first and not self._prepared:
            self._prepare()
        self._timer.begin_step(iteration)

    def end_step(self, iteration, *, successful):
        self._check_process()
        if self._defer_close and iteration == self._timer.last:
            if self._last_committed or iteration != self._timer.pending or successful is not True:
                raise RuntimeError('last update did not commit exactly once')
            self._last_committed = True
            return None
        return self._publish(self._timer.end_step(iteration, successful=successful))

    def finalize_diagnostic(self):
        """Publish only a provisional candidate after every train-end callback."""
        self._check_process()
        if not self._defer_publication or not self._closed or self._finalized:
            raise RuntimeError('diagnostic window did not close exactly once')
        self._timer.sync()
        self.dist.barrier(group=self.group)
        self._finalized = True
        if self.rank == 0:
            if self._candidate is None:
                raise RuntimeError('coordinator timing is missing')
            return self._publish(self._candidate, provisional=True)
        return None

    def _publish(self, result, *, provisional=False):
        import json
        import os
        import tempfile
        if result is None:
            return None
        result['session'] = self.session
        if provisional:
            result['status'] = 'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES'
        # Exclusive hard link makes a fully fsynced record visible atomically.
        # A crash before link leaves only a STARTED claim and/or a temp file.
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.output,
                                             prefix='.result-', delete=False) as stream:
                temp_path = stream.name
                json.dump(result, stream, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temp_path, self.output / ('candidate.json' if provisional else 'result.json'))
            fd = os.open(self.output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            if temp_path is not None:
                os.unlink(temp_path)
        return result


class WindowCallbacks:
    """Installed around the sole ActionTrainCallback via CallbackManager.

    The timer closes at the *next* step's start, so reporting, any checkpoint,
    and post-step work following the last measured update remain in the time.
    Evaluation/checkpoint costs should be controlled by the measured recipe.
    """
    def __init__(self, callback, *, first, last, out, session, timer_factory=None,
                 diagnostic_stop_step=None):
        from pathlib import Path
        self.callback, self.first, self.last = callback, first, last
        self.out, self.session = Path(out), session
        self.timer_factory = timer_factory or DistributedCoordinatorWindow
        self.timer = None
        self.diagnostic_stop_step = diagnostic_stop_step

    def before_step(self, context):
        iteration = context.train_state.iteration + 1
        if iteration < self.first or iteration > self.last + 1:
            return
        if self.timer is None:
            if iteration != self.first:
                raise RuntimeError('timed window start was missed')
            import torch
            import torch.distributed as dist
            loader = self.callback.runtime.loader
            if (dist.get_world_size() != 16 or loader.dp_size != 16
                    or loader.dp_rank != dist.get_rank()):
                raise RuntimeError('timing requires unreplicated WORLD16 data parallelism')
            self.timer = self.timer_factory(first=self.first, last=self.last,
                output=self.out / 'flash_mfu_window' / self.session, session=self.session,
                sync=torch.cuda.synchronize, defer_close=True,
                **({'defer_publication': True} if self.diagnostic_stop_step is not None else {}))
        self.timer.begin_step(iteration)

    def after_step(self, context):
        iteration = context.train_state.iteration + 1
        if self.first <= iteration <= self.last:
            if self.timer is None:
                raise RuntimeError('timed update finished without its start')
            self.timer.end_step(iteration, successful=not context.skipped_iter)

    def after_train(self, context):
        if (self.diagnostic_stop_step is None or self.timer is None
                or context.train_state.iteration != self.diagnostic_stop_step):
            raise RuntimeError('diagnostic did not finish its requested training horizon')
        return self.timer.finalize_diagnostic()


def window_from_environment(environ, *, callback, out, settings, resume_iteration, diagnostic_stop_step=None):
    """Parse explicit opt-in; return None for unchanged default behavior."""
    import re
    spec = environ.get('QWEN_FLASH_MFU_WINDOW')
    session = environ.get('QWEN_FLASH_MFU_SESSION')
    if spec is None and session is None:
        return None
    if (not isinstance(spec, str) or not re.fullmatch(r'[1-9][0-9]*:[1-9][0-9]*', spec)
            or not isinstance(session, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', session)):
        raise ValueError('MFU window requires FIRST:LAST and a run-unique safe session')
    first, last = (int(x) for x in spec.split(':'))
    if (not settings.model.is_flash_next or settings.train.precision != 'bf16'
            or any(getattr(settings.parallel, name) != 1 for name in ('tp', 'pp', 'cp'))
            or settings.train.router_metrics_interval != 1):
        raise ValueError('MFU window requires Flash-Next BF16 TP=PP=CP=1 with router metrics every step')
    if (last - first + 1 < 50 or first <= (resume_iteration or 0)
            or last >= settings.train.train_iters):
        raise ValueError('MFU window requires 50 future steps and a following step for full closure')
    if diagnostic_stop_step is not None and (type(diagnostic_stop_step) is not int or last >= diagnostic_stop_step):
        raise ValueError('diagnostic MFU window needs a following step before diagnostic exit')
    return WindowCallbacks(callback, first=first, last=last, out=out, session=session,
                           diagnostic_stop_step=diagnostic_stop_step)


def install_window_callbacks(callback, window, manager_type):
    """Place start before and end after the action callback; caller owns manager."""
    if window is None:
        return [callback]
    manager = manager_type()
    manager.register('on_train_step_start', window.before_step)
    manager.add(callback)
    manager.register('on_train_step_end', window.after_step)
    if window.diagnostic_stop_step is not None:
        manager.register('on_train_end', window.after_train)
    return manager


def validate_diagnostic_window_callbacks(callbacks, *, output, stop_step, manager_type, final_gate=None):
    """Accept only the exact pinned manager composition around one action callback."""
    from pathlib import Path
    if type(callbacks) is not manager_type:
        raise ValueError('diagnostic MFU requires the pinned callback manager')
    starts = callbacks.list_callbacks('on_train_step_start')
    ends = callbacks.list_callbacks('on_train_step_end')
    if len(starts) != 2 or len(ends) != 2:
        raise ValueError('diagnostic MFU requires exactly one start/end timing hook')
    window = getattr(starts[0], '__self__', None)
    if (type(window) is not WindowCallbacks or starts[0] != window.before_step
            or ends[-1] != window.after_step):
        raise ValueError('diagnostic MFU callback ordering is invalid')
    action = window.callback
    if (not getattr(action, 'memory_diagnostic', False)
            or getattr(action, 'flash_mfu_interval', None) != 1
            or Path(action.out).resolve() != Path(output).resolve()
            or Path(window.out).resolve() != Path(output).resolve()
            or type(stop_step) is not int or window.last >= stop_step
            or window.diagnostic_stop_step != stop_step):
        raise ValueError('diagnostic MFU callback or following-step boundary is invalid')
    reference = manager_type()
    reference.add(action)
    for event in callbacks.events:
        expected = reference.list_callbacks(event)
        if event == 'on_train_step_start':
            expected = [window.before_step, *expected]
        elif event == 'on_train_step_end':
            expected = [*expected, window.after_step]
        elif event == 'on_train_end':
            expected = [*expected, window.after_train]
            if final_gate is not None:
                expected.append(final_gate.after_train)
        if callbacks.list_callbacks(event) != expected:
            raise ValueError(f'diagnostic MFU has unexpected or reordered callback: {event}')
    return action, window
