"""Fail-closed contracts for node-local diagnostic teardown grace."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


spec = importlib.util.spec_from_file_location(
    'flash_next_teardown_guard', Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_teardown_guard.py'
)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
sys.modules['flash_next_teardown_guard'] = guard
supervisor_spec = importlib.util.spec_from_file_location(
    'flash_next_teardown_supervisor',
    Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_teardown_supervisor.py',
)
supervisor = importlib.util.module_from_spec(supervisor_spec)
supervisor_spec.loader.exec_module(supervisor)


def trace(path, rank, steps):
    path.write_text(''.join(json.dumps({'rank': rank, 'iteration': i, 'optimizer_step': i,
                                        'global_id': i - 1}) + '\n' for i in range(1, steps + 1)))


def create_node(tmp_path, node=0, steps=3):
    markers, traces = tmp_path / 'markers', tmp_path / 'traces'
    markers.mkdir(); traces.mkdir()
    for rank in range(node * 8, node * 8 + 8):
        path = traces / f'dp_rank_{rank:05d}.jsonl'
        trace(path, rank, steps)
        identity = guard.start_rank(markers, rank, rank % 8, 16, pid=rank + 100, start_ticks=rank + 200)
        guard.finish_rank(markers, identity, path, steps, now_ns=1000 + rank)
    return markers, traces


def test_all_eight_rank_markers_and_final_traces_are_required(tmp_path):
    markers, traces = create_node(tmp_path)
    assert guard.local_ranks_finished(markers, traces, 0, 3, 2000) == 1007
    (markers / 'finish_00005.json').unlink()
    assert guard.local_ranks_finished(markers, traces, 0, 3, 2000) is None


@pytest.mark.parametrize('corruption', ['wrong_rank', 'wrong_pid', 'duplicate_pid', 'wrong_hash',
                                        'missing_step', 'wrong_optimizer_step', 'future_timestamp', 'symlink'])
def test_forged_or_incomplete_evidence_never_enables_grace(tmp_path, corruption):
    markers, traces = create_node(tmp_path)
    file = markers / 'finish_00004.json'
    value = json.loads(file.read_text())
    if corruption == 'wrong_rank': value['rank'] = 5
    if corruption == 'wrong_pid': value['pid'] += 1
    if corruption == 'wrong_hash': value['trace_sha256'] = '0' * 64
    if corruption == 'future_timestamp': value['finished_monotonic_ns'] = 2001
    if corruption == 'duplicate_pid':
        other = json.loads((markers / 'start_00003.json').read_text())
        start = markers / 'start_00004.json'
        start_value = json.loads(start.read_text())
        start_value.update(pid=other['pid'], start_ticks=other['start_ticks'])
        start.write_text(json.dumps(start_value))
        value.update(pid=other['pid'], start_ticks=other['start_ticks'])
    if corruption == 'missing_step': trace(traces / 'dp_rank_00004.jsonl', 4, 2)
    if corruption == 'wrong_optimizer_step':
        path = traces / 'dp_rank_00004.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[-1]['optimizer_step'] = 2
        path.write_text(''.join(json.dumps(x) + '\n' for x in rows))
    if corruption == 'symlink':
        target = tmp_path / 'real.json'
        file.rename(target)
        file.symlink_to(target)
    else:
        file.write_text(json.dumps(value))
    assert guard.local_ranks_finished(markers, traces, 0, 3, 2000) is None


def test_return_and_zero_exit_mark_but_nonzero_and_exception_do_not(tmp_path):
    path, markers = tmp_path / 'trace', tmp_path / 'markers'
    markers.mkdir(); trace(path, 0, 1)
    identity = guard.start_rank(markers, 0, 0, 16, pid=123, start_ticks=456)
    with pytest.raises(SystemExit, match='7'):
        guard.run_and_mark(lambda: (_ for _ in ()).throw(SystemExit(7)), markers, identity, path, 1)
    assert not (markers / 'finish_00000.json').exists()
    with pytest.raises(RuntimeError):
        guard.run_and_mark(lambda: (_ for _ in ()).throw(RuntimeError()), markers, identity, path, 1)
    assert not (markers / 'finish_00000.json').exists()
    with pytest.raises(SystemExit):
        guard.run_and_mark(lambda: (_ for _ in ()).throw(SystemExit(0)), markers, identity, path, 1)
    assert (markers / 'finish_00000.json').exists()


def test_grace_only_for_gpu_stale_and_bounded_from_last_rank_completion():
    grace = guard.TeardownGrace(120)
    start = 10**9
    assert not grace.defer('gpu samples stale', start + 1, None)
    assert not grace.defer('memory samples stale', start + 1, start)
    assert not grace.defer('progress samples stale', start + 1, start)
    assert not grace.defer('gpu exited or identity changed', start + 1, start)
    assert grace.defer('gpu samples stale', start + 1, start)
    assert grace.defer('gpu samples stale', start + 119 * 10**9, start)
    assert not grace.defer('gpu samples stale', start + 120 * 10**9, start)
    assert not grace.defer('gpu samples stale', start + 121 * 10**9, start + 1)


def test_grace_never_hides_other_observer_or_abort_failures(monkeypatch):
    class FakeSupervisor:
        def __init__(self):
            self.watches = [SimpleNamespace(identity=SimpleNamespace(name=n)) for n in ('gpu', 'memory', 'progress')]
            self.errors = {'gpu': 'gpu samples stale'}
            self.abort = False
        def check(self, now):
            if self.abort:
                return 'memory guard reported local abort'
            for watch in self.watches:
                if watch.identity.name in self.errors:
                    return self.errors[watch.identity.name]
            return None
    events = []
    monkeypatch.setattr(supervisor, 'local_ranks_finished', lambda *args, **kwargs: 100)
    original = FakeSupervisor.check
    undo = supervisor.install_grace(FakeSupervisor, completion='x', traces='y', node=0, final_step=12,
                                    seconds=120, on_defer=events.append)
    subject = FakeSupervisor()
    try:
        assert subject.check(101) is None and events[-1]['success'] is False
        subject.errors['memory'] = 'memory samples stale'
        assert subject.check(102) == 'memory samples stale'
        del subject.errors['memory']
        subject.errors['progress'] = 'progress exited or identity changed'
        assert subject.check(103) == 'progress exited or identity changed'
        del subject.errors['progress']
        subject.abort = True
        assert subject.check(104) == 'memory guard reported local abort'
        subject.abort = False
        assert subject.check(100 + 120 * 10**9) == 'gpu samples stale'
    finally:
        undo()
    assert FakeSupervisor.check is original


def test_ga4_trace_requires_four_microbatches_per_update(tmp_path):
    path = tmp_path / 'trace.jsonl'
    rows = [{'rank': 0, 'iteration': n // 4 + 1, 'optimizer_step': n // 4 + 1, 'global_id': n}
            for n in range(12)]
    path.write_text(''.join(json.dumps(x) + '\n' for x in rows))
    assert len(guard.check_trace(path, 0, 3, ga=4)) == 64
    rows[5]['optimizer_step'] = 1
    path.write_text(''.join(json.dumps(x) + '\n' for x in rows))
    with pytest.raises(ValueError):
        guard.check_trace(path, 0, 3, ga=4)
