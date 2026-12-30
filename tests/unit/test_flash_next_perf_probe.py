"""CPU contracts for the opt-in Flash-Next host/NVTX probe."""

import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest


spec = importlib.util.spec_from_file_location(
    'flash_next_perf_probe', Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_perf_probe.py'
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
report_spec = importlib.util.spec_from_file_location(
    'flash_next_perf_report', Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_perf_report.py'
)
report = importlib.util.module_from_spec(report_spec)
report_spec.loader.exec_module(report)
prep_spec = importlib.util.spec_from_file_location(
    'flash_next_prepare_perf_snapshot',
    Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_prepare_perf_snapshot.py',
)
prep = importlib.util.module_from_spec(prep_spec)
prep_spec.loader.exec_module(prep)
preflight_spec = importlib.util.spec_from_file_location(
    'flash_next_perf_preflight', Path(__file__).resolve().parents[2] / 'tools' / 'flash_next_perf_preflight.py'
)
preflight = importlib.util.module_from_spec(preflight_spec)
preflight_spec.loader.exec_module(preflight)


class Tick:
    def __init__(self):
        self.value = 0

    def __call__(self):
        self.value += 10
        return self.value


class FakeNVTX:
    def __init__(self):
        self.events = []

    def range_push(self, name):
        self.events.append(('push', name))

    def range_pop(self):
        self.events.append(('pop', None))


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def manager(iteration):
    return SimpleNamespace(callback_context=SimpleNamespace(train_state=SimpleNamespace(iteration=iteration)))


def test_only_selected_steps_write_nested_host_timing(tmp_path):
    path = tmp_path / 'rank.jsonl'
    nvtx = FakeNVTX()
    recorder = probe.Recorder(2, 2, 3, path, nvtx=nvtx, clock=Tick())
    inner = recorder.stage('inner', lambda: 7)
    outer = recorder.stage('outer', lambda: inner() + 1)
    step = recorder.step(lambda **kwargs: outer())
    trigger = recorder.callback(lambda *args: None)
    ctx = manager(1)
    trigger(ctx, 'on_train_step_start')
    assert step(iteration=1) == 8
    trigger(ctx, 'on_train_step_end')
    assert not path.exists()
    ctx.callback_context.train_state.iteration = 2
    trigger(ctx, 'on_train_step_start')
    assert step(iteration=2) == 8
    trigger(ctx, 'on_train_step_end')
    row, = read(path)
    assert row['rank'] == 3 and row['iteration_arg'] == 2 and row['status'] == 'returned'
    assert row['stages']['inner'] == {'calls': 1, 'host_ns': 10}
    assert row['stages']['outer'] == {'calls': 1, 'host_ns': 30}
    assert row['train_step_host_ns'] == 50
    assert row['previous_callback_iteration'] == 1
    assert row['since_previous_callback_start_ns'] is not None
    assert nvtx.events == [('push', 'flash.callback_start'), ('pop', None),
                           ('push', 'flash.train_step'), ('push', 'flash.outer'),
                           ('push', 'flash.inner'), ('pop', None), ('pop', None), ('pop', None),
                           ('push', 'flash.callback_end'), ('pop', None)]
    with pytest.raises(RuntimeError, match='iteration keyword'):
        step()


def test_exception_is_reported_and_range_closed(tmp_path):
    path, nvtx = tmp_path / 'rank.jsonl', FakeNVTX()
    recorder = probe.Recorder(0, 2, 0, path, nvtx=nvtx, clock=Tick())
    def fail():
        raise LookupError('private message excluded')
    trigger = recorder.callback(lambda *args: None)
    trigger(manager(1), 'on_train_step_start')
    wrapped = recorder.step(lambda **kwargs: recorder.stage('failure', fail)())
    with pytest.raises(LookupError):
        wrapped(iteration=1)
    row, = read(path)
    assert row['status'] == 'raised' and row['train_step_exception_type'] == 'LookupError'
    assert row['stages']['failure']['calls'] == 1
    assert 'private' not in path.read_text()
    assert nvtx.events[-2:] == [('pop', None), ('pop', None)]


def test_invalid_window_rejected(tmp_path):
    with pytest.raises(ValueError):
        probe.Recorder(2, 1, 0, tmp_path / 'x')
    with pytest.raises(ValueError):
        probe.Recorder(0, 1, -1, tmp_path / 'x')


def test_worker_thread_counts_and_callback_failure(tmp_path):
    path = tmp_path / 'rank.jsonl'
    recorder = probe.Recorder(0, 1, 0, path, probe_sha256='a' * 64)
    trigger = recorder.callback(lambda *args: None)
    ctx = manager(0)
    trigger(ctx, 'on_train_step_start')
    wrapped = recorder.stage('thread_stage', lambda: None)
    threads = [threading.Thread(target=lambda: [wrapped() for _ in range(10)]) for _ in range(3)]
    step = recorder.step(lambda **kwargs: ([t.start() for t in threads], [t.join() for t in threads]))
    step(iteration=0)
    trigger(ctx, 'on_train_step_end')
    assert read(path)[0]['stages']['thread_stage']['calls'] == 30
    ctx.callback_context.train_state.iteration = 1
    def fail_end(_manager, event):
        if event == 'on_train_step_end':
            raise OSError('bad callback')
    broken = recorder.callback(fail_end)
    broken(ctx, 'on_train_step_start')
    recorder.step(lambda **kwargs: None)(iteration=1)
    with pytest.raises(OSError):
        broken(ctx, 'on_train_step_end')
    row = read(path)[1]
    assert row['status'] == 'raised' and row['exception_type'] == 'OSError'
    assert row['stages']['callback_end']['calls'] == 1


def make_modules():
    def method(*args, **kwargs):
        return 'original'
    def cls(name, names):
        return type(name, (), {key: method for key in names})
    return {
        'training': SimpleNamespace(train_step=method),
        'callbacks': SimpleNamespace(CallbackManager=cls('CallbackManager', ['trigger'])),
        'schedules': SimpleNamespace(forward_step=method, backward_step=method),
        'qsa_attention': SimpleNamespace(qsa_core_with_aux=method),
        'bucketed': SimpleNamespace(BucketedCPUShardAdamW=cls('Bucketed', ['step'])),
        'optimizer': SimpleNamespace(MixedPrecisionOptimizer=cls('Mixed', ['step']),
                                     ChainedOptimizer=cls('Chain', ['step'])),
        'group': SimpleNamespace(FsdpParameterGroup=cls('Group', ['unshard_parameters', 'wait_for_unshard',
                                      'reduce_inner_gradients', 'reduce_outer_gradients'])),
        'context': SimpleNamespace(FsdpContext=cls('Context', ['finish_grad_sync'])),
    }


def test_patch_and_rollback_are_complete(tmp_path):
    modules = make_modules()
    original = modules['training'].train_step
    original_forward = modules['schedules'].forward_step
    undo = probe.install(probe.Recorder(1, 1, 0, tmp_path / 'x'), modules)
    assert modules['training'].train_step is not original
    assert modules['schedules'].forward_step() == 'original'
    undo()
    assert modules['training'].train_step is original
    assert modules['schedules'].forward_step is original_forward
    del modules['context'].FsdpContext.finish_grad_sync
    with pytest.raises(AttributeError):
        probe.install(probe.Recorder(1, 1, 0, tmp_path / 'y'), modules)
    assert modules['training'].train_step is original
    assert modules['schedules'].forward_step is original_forward


def test_report_requires_complete_unique_rank_steps_and_matching_probe(tmp_path):
    files = []
    for rank in range(2):
        path = tmp_path / f'rank_{rank}.jsonl'
        recorder = probe.Recorder(9, 10, rank, path, clock=Tick(), probe_sha256='a' * 64)
        fn = recorder.step(lambda **kwargs: recorder.stage('forward', lambda: None)())
        trigger = recorder.callback(lambda *args: None)
        ctx = manager(9)
        trigger(ctx, 'on_train_step_start')
        fn(iteration=9)
        trigger(ctx, 'on_train_step_end')
        ctx.callback_context.train_state.iteration = 10
        trigger(ctx, 'on_train_step_start')
        fn(iteration=10)
        trigger(ctx, 'on_train_step_end')
        files.append(path)
    result = report.summarize(files, world_size=2, first=9, last=10)
    assert result['rank_steps'] == 4 and result['stages']['forward']['rank_steps_observed'] == 4
    assert result['probe_sha256'] == 'a' * 64
    with pytest.raises(ValueError, match='missing rank'):
        report.summarize(files[:1], world_size=2, first=9, last=10)
    with pytest.raises(ValueError, match='duplicate'):
        report.summarize(files + files[:1], world_size=2, first=9, last=10)
    data = files[1].read_text().replace('a' * 64, 'b' * 64)
    files[1].write_text(data)
    with pytest.raises(ValueError, match='probe hashes'):
        report.summarize(files, world_size=2, first=9, last=10)


def test_snapshot_preserves_source_and_no_save_and_rebinds_manifest(tmp_path):
    base = tmp_path / 'base'
    base.mkdir()
    launcher = ('before\n' + prep.ORIGINAL + ' --no-checkpoint --memory-diagnostic\n').encode()
    (base / 'train_node.sh').write_bytes(launcher)
    (base / 'source.py').write_text('unchanged model\n')
    old_manifest = ''.join(f'{prep.sha((base / n).read_bytes())}  {n}\n'
                           for n in ('source.py', 'train_node.sh')).encode()
    (base / 'source.sha256').write_bytes(old_manifest)
    probe_file = tmp_path / 'probe.py'
    probe_file.write_text('probe\n')
    target = tmp_path / 'target'
    manifest_sha, _ = prep.prepare(base, target, probe_file, prep.sha(old_manifest))
    assert (target / 'source.py').read_text() == 'unchanged model\n'
    assert (target / 'train_node.sh').read_text() == launcher.decode().replace(prep.ORIGINAL, prep.REPLACEMENT)
    assert (target / 'tools/flash_next_perf_probe.py').read_text() == 'probe\n'
    assert prep.sha((target / 'source.sha256').read_bytes()) == manifest_sha
    assert '--no-checkpoint --memory-diagnostic' in (target / 'train_node.sh').read_text()
    assert (target / 'PROBE_PREPARED_ONLY').exists()
    with pytest.raises(FileExistsError):
        prep.prepare(base, target, probe_file, prep.sha(old_manifest))


def test_resource_preflight_rejects_busy_or_missing_gpus(monkeypatch):
    idle = '\n'.join(f'{i}, GPU-{i}, NVIDIA H100, 0, 81559, 0' for i in range(8))
    def sample(output, apps=''):
        monkeypatch.setattr(preflight, 'command', lambda args, **kwargs:
                            apps if '--query-compute-apps=pid' in args else output)
        return preflight.resource_sample()
    assert len(sample(idle)) == 8
    with pytest.raises(ValueError, match='idle H100'):
        sample(idle, '1234')
    with pytest.raises(ValueError, match='idle H100'):
        sample(idle.replace('0, GPU-0, NVIDIA H100, 0,', '0, GPU-0, NVIDIA H100, 128,'))
    with pytest.raises(ValueError, match='idle H100'):
        sample('\n'.join(idle.splitlines()[:7]))


def test_snapshot_opt_in_binds_teardown_wrapper_and_requires_both_scripts(tmp_path):
    base = tmp_path / 'base'
    base.mkdir()
    launcher = (prep.DIAGNOSTIC_ORIGINAL + prep.COPY_ORIGINAL + prep.SUPERVISOR_ORIGINAL + prep.ORIGINAL)
    (base / 'train_node.sh').write_text(launcher)
    old_manifest = f'{prep.sha(launcher.encode())}  train_node.sh\n'.encode()
    (base / 'source.sha256').write_bytes(old_manifest)
    probe_file, guard_file, supervisor_file = [tmp_path / name for name in ('p.py', 'g.py', 's.py')]
    for path in (probe_file, guard_file, supervisor_file):
        path.write_text(path.name)
    with pytest.raises(ValueError, match='both teardown'):
        prep.prepare(base, tmp_path / 'bad', probe_file, prep.sha(old_manifest), teardown_guard=guard_file)
    target = tmp_path / 'target'
    prep.prepare(base, target, probe_file, prep.sha(old_manifest), teardown_guard=guard_file,
                 teardown_supervisor=supervisor_file)
    final = (target / 'train_node.sh').read_text()
    assert prep.DIAGNOSTIC_TEARDOWN in final and prep.SUPERVISOR_TEARDOWN in final
    assert prep.COPY_TEARDOWN in final and prep.REPLACEMENT in final
    manifest = (target / 'source.sha256').read_text()
    assert 'tools/flash_next_teardown_guard.py' in manifest
    assert 'tools/flash_next_teardown_supervisor.py' in manifest


def test_snapshot_binds_collision_observer_and_strict_terminal_guard(tmp_path):
    base = tmp_path / 'base'; base.mkdir()
    launcher = (prep.DIAGNOSTIC_ORIGINAL + prep.COPY_ORIGINAL + prep.SUPERVISOR_ORIGINAL + prep.ORIGINAL
                + prep.STRICT_INIT_ORIGINAL + prep.STRICT_START_ORIGINAL + prep.STRICT_REAP_ORIGINAL
                + prep.STRICT_COPY_ORIGINAL + prep.STRICT_FINISH_ORIGINAL + prep.GPU_OBSERVER_ORIGINAL
                + "            printf '%s\\n' 'local supervisor failed'\n"
                + "            printf '%s\\n' 'TCP peer watchdog exited'\n"
                + "                printf '%s\\n' 'invalid local supervisor heartbeat'\n"
                + "                printf '%s\\n' 'local supervisor heartbeat stale'\n")
    (base / 'train_node.sh').write_text(launcher)
    manifest = f'{prep.sha(launcher.encode())}  train_node.sh\n'.encode()
    (base / 'source.sha256').write_bytes(manifest)
    files = [tmp_path / f'{i}.py' for i in range(5)]
    for path in files: path.write_text(path.name)
    target = tmp_path / 'target'
    prep.prepare(base, target, files[0], prep.sha(manifest), teardown_guard=files[1], teardown_supervisor=files[2],
                 terminal_checker=files[3], overlap_observer=files[4])
    final = (target / 'train_node.sh').read_text()
    assert prep.GPU_OBSERVER_OVERLAP in final and 'flash_next_overlap_gpu_observer.py' in final
    assert 'tools/flash_next_overlap_gpu_observer.py' in (target / 'source.sha256').read_text()
