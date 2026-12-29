import gc
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest

PATH = Path(__file__).parents[2] / 'tools' / 'flash_next_allocator_phases.py'
spec = importlib.util.spec_from_file_location('flash_alloc_phases_test', PATH)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class MockOOM(Exception):
    pass


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_success_exception_and_no_retained_tensors(tmp_path):
    stats = {'allocated_bytes.all.current': 9, 'num_alloc_retries': 2, 'num_ooms': 0,
             'not_a_counter': object()}
    path = tmp_path / 'rank.jsonl'
    recorder = probe.Recorder(path, 1, lambda: stats, oom_type=MockOOM, clock=lambda: 4)
    recorder.active = True
    class Token:
        pass
    token = Token()
    ref = weakref.ref(token)
    def target(value):
        return value
    result = recorder.stage('qsa_core_and_kl', target)(token)
    assert result is token
    del result, token
    gc.collect()
    assert ref() is None
    exc = MockOOM('sensitive data must not be recorded')
    def fail():
        raise exc
    with pytest.raises(MockOOM) as caught:
        recorder.stage('fsdp_unshard', fail)()
    assert caught.value is exc
    events = read(path)
    assert [e['event'] for e in events] == ['enter', 'enter', 'exception']
    assert events[-1]['exception_type'] == 'torch_cuda_out_of_memory'
    assert events[0]['stats'] == {'allocated_bytes.all.current': 9, 'num_alloc_retries': 2, 'num_ooms': 0}
    assert 'sensitive' not in path.read_text()


def test_nccl_error_remains_generic_and_telemetry_failure_does_not_mask(tmp_path):
    path = tmp_path / 'rank.jsonl'
    recorder = probe.Recorder(path, 0, lambda: {}, oom_type=MockOOM)
    recorder.active = True
    exc = RuntimeError('Cuda failure 2 out of memory')
    def fail():
        raise exc
    with pytest.raises(RuntimeError) as caught:
        recorder.stage('finalize_model_grads', fail)()
    assert caught.value is exc
    assert read(path)[-1]['exception_type'] == 'RuntimeError'
    path.unlink()
    path.mkdir()  # Force all later logging to fail.
    with pytest.raises(RuntimeError) as caught:
        recorder.stage('fsdp_finish_grad_sync', fail)()
    assert caught.value is exc and recorder.io_failed


def test_cap_keeps_exception_and_first_step(tmp_path):
    path = tmp_path / 'rank.jsonl'
    recorder = probe.Recorder(path, 0, lambda: {}, oom_type=MockOOM)
    def work(*, iteration):
        for _ in range(probe.MAX_PER_PHASE + 4):
            recorder.sample('qsa')
        recorder.sample('qsa', 'exception', 'RuntimeError')
    step = recorder.train_step(work)
    step(iteration=1)
    assert read(path) == []
    step(iteration=0)
    events = read(path)
    assert sum(e['phase'] == 'qsa' and e['event'] == 'enter' for e in events) == probe.MAX_PER_PHASE
    assert events[-1]['event'] == 'exception'
    assert recorder.active
    recorder.callback(lambda _manager, _event: None)(None, 'on_train_step_end')
    assert not recorder.active and read(path)[-1]['phase'] == 'callback_step_end'


def test_install_rolls_back_and_restores(tmp_path):
    recorder = probe.Recorder(tmp_path / 'rank.jsonl', 0, lambda: {}, oom_type=MockOOM)
    class C:
        def trigger(self, event):
            pass
    training = SimpleNamespace(train_step=lambda **kw: None, finalize_model_grads=lambda: None)
    schedules = SimpleNamespace(forward_step=lambda: None, backward_step=lambda: None)
    qsa = SimpleNamespace(qsa_core_with_aux=lambda: None)
    original = training.train_step
    # Missing later targets must not leave earlier methods patched.
    broken = {'training': training, 'callbacks': SimpleNamespace(CallbackManager=C),
              'schedules': schedules, 'qsa': qsa, 'optimizer': SimpleNamespace(),
              'bucketed': SimpleNamespace(), 'group': SimpleNamespace(), 'context': SimpleNamespace()}
    with pytest.raises(AttributeError):
        probe.install(recorder, broken)
    assert training.train_step is original
    class Optim:
        def step(self):
            pass
    class Group:
        def unshard_parameters(self): pass
        def wait_for_unshard(self): pass
        def reduce_inner_gradients(self): pass
        def reduce_outer_gradients(self): pass
    class Context:
        def finish_grad_sync(self): pass
    broken.update(optimizer=SimpleNamespace(MixedPrecisionOptimizer=Optim, ChainedOptimizer=type('Chained', (), {'step': lambda self: None})),
                  bucketed=SimpleNamespace(BucketedCPUShardAdamW=type('Bucketed', (), {'step': lambda self: None})),
                  group=SimpleNamespace(FsdpParameterGroup=Group), context=SimpleNamespace(FsdpContext=Context))
    undo = probe.install(recorder, broken)
    assert training.train_step is not original
    undo()
    assert training.train_step is original


def test_no_sync_or_gpu_allocator_when_disabled(tmp_path):
    path = tmp_path / 'rank.jsonl'
    def forbidden():
        pytest.fail('disabled recorder queried CUDA')
    recorder = probe.Recorder(path, 0, forbidden, oom_type=MockOOM)
    assert recorder.stage('qsa', lambda: 5)() == 5
    assert path.read_text() == ''
    text = PATH.read_text()
    assert 'torch.cuda.synchronize(' not in text
    assert 'torch.cuda.mem_get_info(' not in text
