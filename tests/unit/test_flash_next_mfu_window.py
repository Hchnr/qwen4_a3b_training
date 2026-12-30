"""The coordinator interval brackets all ranks, and failures don't emit timing."""
from pathlib import Path
import threading
import time

import pytest

from qwen_sft.megatron.flash_next import mfu_window as module


def test_real_threads_bracket_slowest_start_and_end():
    barrier = threading.Barrier(2, timeout=5)
    events, payload, errors = {}, [], []
    def worker(rank):
        try:
            timer = module.CoordinatorWindow(rank=rank, world_size=2, first=3, last=52,
                                              sync=lambda: None, barrier=barrier.wait)
            if rank:
                time.sleep(0.03)
            for i in range(3, 53):
                timer.begin_step(i)
                if i == 3:
                    events[f'start{rank}'] = time.monotonic_ns()
                if rank and i == 52:
                    time.sleep(0.03)
                if i == 52:
                    events[f'end{rank}'] = time.monotonic_ns()
                result = timer.end_step(i, successful=True)
                if result:
                    payload.append(result)
        except Exception as exc:
            errors.append(exc)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(6)
    assert not any(t.is_alive() for t in ts)
    assert not errors and len(payload) == 1
    start, end = payload[0]['coordinator_start_ns'], payload[0]['coordinator_end_ns']
    assert start <= min(events['start0'], events['start1'])
    assert end >= max(events['end0'], events['end1'])
    assert end - start >= 50_000_000
    assert payload[0]['status'] == 'REQUIRES_BINDING_TO_COMMITTED_RANK_TRACES'


def test_skipped_and_missing_steps_cannot_produce_record():
    timer = module.CoordinatorWindow(rank=0, world_size=1, first=1, last=50,
                                      sync=lambda: None, barrier=lambda: None)
    timer.begin_step(1)
    with pytest.raises(RuntimeError):
        timer.end_step(1, successful=False)
    with pytest.raises(RuntimeError):
        timer.begin_step(2)


def test_window_requires_50_and_monotonic_clock():
    with pytest.raises(ValueError):
        module.CoordinatorWindow(rank=0, world_size=1, first=1, last=49,
                                 sync=lambda: None, barrier=lambda: None)
    timer = module.CoordinatorWindow(rank=0, world_size=1, first=1, last=50,
                                     sync=lambda: None, barrier=lambda: None, clock=lambda: 100)
    for i in range(1, 51):
        timer.begin_step(i)
        if i != 50:
            timer.end_step(i, successful=True)
    with pytest.raises(ValueError, match='monotonic'):
        timer.end_step(50, successful=True)


def _gloo_worker(rank, init_file, out_dir, statuses, mode):
    import json
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2,
                            timeout=timedelta(seconds=4))
    status = {'rank': rank}
    try:
        session = 'other' if mode == 'disagree' and rank == 1 else 'same-run'
        timer = module.DistributedCoordinatorWindow(first=1, last=50, output=out_dir, session=session,
                                                    sync=lambda: None, defer_close=mode == 'deferred')
        for i in range(1, 51):
            timer.begin_step(i)
            if mode == 'rank_failure' and rank == 1 and i == 13:
                raise RuntimeError('injected failed update')
            timer.end_step(i, successful=True)
        if mode == 'deferred':
            status['premature_result'] = Path(out_dir, 'result.json').exists()
            timer.begin_step(51)
        status['state'] = 'ok'
    except Exception as exc:
        status.update(state='error', message=str(exc))
    finally:
        dist.destroy_process_group()
    Path(statuses, f'{rank}.json').write_text(json.dumps(status))


def _run_gloo(tmp_path, run_name, output, mode):
    import json
    import torch.multiprocessing as mp

    run = tmp_path / run_name
    run.mkdir()
    statuses = run / 'statuses'
    statuses.mkdir()
    mp.start_processes(_gloo_worker, args=(str(run / 'rdzv'), str(output), str(statuses), mode),
                       nprocs=2, join=True, start_method='fork')
    return [json.loads((statuses / f'{i}.json').read_text()) for i in range(2)]


def test_gloo_world_success_and_one_shot_restart(tmp_path):
    import json
    output = tmp_path / 'measurement'
    first = _run_gloo(tmp_path, 'success', output, 'success')
    assert [x['state'] for x in first] == ['ok', 'ok']
    payload = json.loads((output / 'result.json').read_text())
    assert payload['completed_updates_per_rank'] == 50 and payload['world_size'] == 2
    assert payload['coordinator_end_ns'] > payload['coordinator_start_ns']
    original = (output / 'result.json').read_bytes()
    second = _run_gloo(tmp_path, 'restart', output, 'success')
    assert [x['state'] for x in second] == ['error', 'error']
    assert all('one-shot' in x['message'] for x in second)
    assert (output / 'result.json').read_bytes() == original


def test_gloo_dropped_rank_never_produces_result(tmp_path):
    output = tmp_path / 'aborted'
    states = _run_gloo(tmp_path, 'failure', output, 'rank_failure')
    assert [x['state'] for x in states] == ['error', 'error']
    assert (output / 'claim.json').is_file()
    assert not (output / 'result.json').exists()
    retry = _run_gloo(tmp_path, 'failed_restart', output, 'success')
    assert [x['state'] for x in retry] == ['error', 'error']
    assert not (output / 'result.json').exists()


def test_gloo_disagreeing_windows_never_claim(tmp_path):
    output = tmp_path / 'disagree'
    states = _run_gloo(tmp_path, 'bad_session', output, 'disagree')
    assert [x['state'] for x in states] == ['error', 'error']
    assert all('disagree' in x['message'] for x in states)
    assert not output.exists()


def test_gloo_deferred_close_waits_for_next_step_boundary(tmp_path):
    output = tmp_path / 'deferred'
    states = _run_gloo(tmp_path, 'deferred_run', output, 'deferred')
    assert [x['state'] for x in states] == ['ok', 'ok']
    assert not any(x['premature_result'] for x in states)
    assert (output / 'result.json').is_file()


def _settings():
    from types import SimpleNamespace as S
    return S(model=S(is_flash_next=True), train=S(precision='bf16', train_iters=100,
             router_metrics_interval=1), parallel=S(tp=1, pp=1, cp=1))


def test_environment_opt_in_and_resume_validation(tmp_path):
    assert module.window_from_environment({}, callback=object(), out=tmp_path, settings=_settings(),
                                          resume_iteration=None) is None
    env = {'QWEN_FLASH_MFU_WINDOW': '11:60', 'QWEN_FLASH_MFU_SESSION': 'run-a'}
    win = module.window_from_environment(env, callback=object(), out=tmp_path, settings=_settings(),
                                         resume_iteration=10)
    assert (win.first, win.last, win.session) == (11, 60, 'run-a')
    with pytest.raises(ValueError):
        module.window_from_environment(env, callback=object(), out=tmp_path, settings=_settings(),
                                       resume_iteration=11)
    for update in ({'QWEN_FLASH_MFU_SESSION': '../escape'}, {'QWEN_FLASH_MFU_WINDOW': '11:59'},
                   {'QWEN_FLASH_MFU_WINDOW': '51:100'}):
        invalid = dict(env, **update)
        with pytest.raises(ValueError):
            module.window_from_environment(invalid, callback=object(), out=tmp_path, settings=_settings(),
                                           resume_iteration=0)
    with pytest.raises(ValueError):
        module.window_from_environment({'QWEN_FLASH_MFU_SESSION': 'orphan'}, callback=object(), out=tmp_path,
                                       settings=_settings(), resume_iteration=None)
    bad = _settings()
    bad.train.router_metrics_interval = 2
    with pytest.raises(ValueError):
        module.window_from_environment(env, callback=object(), out=tmp_path, settings=bad, resume_iteration=0)


def test_installed_hooks_surround_complete_callback_and_close_before_next_step(monkeypatch, tmp_path):
    from types import SimpleNamespace as S
    import torch.distributed as dist

    events = []
    monkeypatch.setattr(dist, 'get_world_size', lambda: 16)
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    class Timer:
        def __init__(self, **kw):
            assert kw['defer_close'] is True
        def begin_step(self, iteration):
            events.append(('window_begin', iteration))
        def end_step(self, iteration, *, successful):
            assert successful
            events.append(('window_end', iteration))
    class Action:
        runtime = S(loader=S(dp_size=16, dp_rank=0))
        def on_train_step_start(self, ctx):
            events.append(('action_start', ctx.train_state.iteration + 1))
        def on_train_step_end(self, ctx):
            # Represents the complete callback, including loader/trace commit.
            events.append(('action_trace_committed', ctx.train_state.iteration + 1))
    class Manager:
        def __init__(self):
            self.events = {'on_train_step_start': [], 'on_train_step_end': []}
        def register(self, name, cb):
            self.events[name].append(cb)
        def add(self, cb):
            for name in self.events:
                self.events[name].append(getattr(cb, name))
        def trigger(self, name, ctx):
            for cb in self.events[name]:
                cb(ctx)
    action = Action()
    window = module.WindowCallbacks(action, first=1, last=50, out=tmp_path, session='one', timer_factory=Timer)
    assert module.install_window_callbacks(action, None, Manager) == [action]
    manager = module.install_window_callbacks(action, window, Manager)
    for i in range(1, 52):
        ctx = S(train_state=S(iteration=i - 1), skipped_iter=False)
        manager.trigger('on_train_step_start', ctx)
        manager.trigger('on_train_step_end', ctx)
    assert events.index(('window_begin', 1)) < events.index(('action_start', 1))
    assert events.index(('action_trace_committed', 50)) < events.index(('window_end', 50))
    assert events.index(('window_end', 50)) < events.index(('window_begin', 51)) < events.index(('action_start', 51))
