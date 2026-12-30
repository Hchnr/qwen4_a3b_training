import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

path = Path(__file__).parents[2] / 'tools/flash_next_finalize_cache.py'
spec = importlib.util.spec_from_file_location('flash_finalize_cache', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def harness(tmp_path, mode='release', ga=2, *, failure=None, order=None):
    order = [] if order is None else order
    calls = {'backward': 0}
    stats = {key: 100 for key in m.STATS}
    def sync(): order.append('sync')
    def stat(): order.append('stats'); return stats
    def nvml(): order.append('nvml'); return {'free': 2, 'used': 3, 'total': 5}
    def release(): order.append('release')
    guard = m.Guard(mode, 4096, 3, tmp_path / 'out.jsonl', sync, stat, nvml, release,
                    clock=iter(range(100)).__next__)
    def backward():
        calls['backward'] += 1
        order.append('backward')
        if failure == 'backward': raise ValueError('original backward')
    def finalize():
        order.append('finalize')
        if failure == 'finalize': raise ValueError('original finalize')
        return 'ok'
    training = SimpleNamespace(finalize_model_grads=finalize)
    schedules = SimpleNamespace(backward_step=backward)
    config = SimpleNamespace(finalize_model_grads_func=None, overlap_moe_expert_parallel_comm=False)
    schedules.get_model_config = lambda _: config
    def schedule(**kw):
        for _ in range(ga): schedules.backward_step()
        result = config.finalize_model_grads_func()
        order.append('after-finalize')
        return result
    schedules.forward_backward_no_pipelining = schedule
    training._get_forward_backward_func = lambda *_a, **_k: schedules.forward_backward_no_pipelining
    undo = m.install(guard, training, schedules)
    config.finalize_model_grads_func = training.finalize_model_grads
    kw = dict(model=object(), num_microbatches=ga, seq_length=4096, micro_batch_size=1)
    return guard, training, schedules, config, undo, kw, order


@pytest.mark.parametrize('mode', ['observe', 'release'])
def test_only_after_all_backwards_before_finalize(tmp_path, mode):
    guard, training, schedules, config, undo, kw, order = harness(tmp_path, mode)
    assert schedules.forward_backward_no_pipelining(**kw) == 'ok'
    assert order[:2] == ['backward', 'backward']
    assert order[2:] == (['sync', 'stats', 'nvml'] + (['release'] if mode == 'release' else []) +
                          ['sync', 'stats', 'nvml', 'finalize', 'after-finalize'])
    rec = json.loads((tmp_path / 'out.jsonl').read_text())
    assert rec['microbatches'] == 2 and rec['before']['allocator']['num_alloc_retries'] == 100
    assert rec['before']['nvml_bytes'] == {'free': 2, 'used': 3, 'total': 5}
    assert rec['action_and_post_sync_ns'] == 1
    undo()
    assert training.finalize_model_grads.__name__ == 'finalize'


def test_rejects_premature_finalization_and_restores_context(tmp_path):
    guard, training, schedules, config, undo, kw, order = harness(tmp_path)
    def early(**_):
        schedules.backward_step()
        config.finalize_model_grads_func()
    with pytest.raises(RuntimeError, match='before all'):
        guard.schedule(early, schedules.get_model_config, training.finalize_model_grads)(**kw)
    assert guard.expected is None and 'release' not in order and 'finalize' not in order
    undo()


def test_exceptions_preserved_without_early_action(tmp_path):
    guard, training, schedules, config, undo, kw, order = harness(tmp_path, failure='backward')
    with pytest.raises(ValueError, match='original backward'):
        schedules.forward_backward_no_pipelining(**kw)
    assert guard.expected is None and 'release' not in order
    undo()


def test_finalize_exception_propagates(tmp_path):
    guard, training, schedules, config, undo, kw, order = harness(tmp_path, failure='finalize')
    with pytest.raises(ValueError, match='original finalize'):
        schedules.forward_backward_no_pipelining(**kw)
    assert order.index('release') < order.index('finalize') and guard.expected is None
    undo()


def test_mismatched_binding_or_geometry_fails_closed(tmp_path):
    guard, training, schedules, config, undo, kw, order = harness(tmp_path)
    config.finalize_model_grads_func = lambda: None
    with pytest.raises(RuntimeError, match='geometry or finalize binding'):
        schedules.forward_backward_no_pipelining(**kw)
    assert not order
    config.finalize_model_grads_func = training.finalize_model_grads
    kw['seq_length'] = 2048
    with pytest.raises(RuntimeError, match='geometry or finalize binding'):
        schedules.forward_backward_no_pipelining(**kw)
    assert not order
    undo()


def test_missing_memory_evidence_stops_before_release(tmp_path):
    guard, training, schedules, config, undo, kw, order = harness(tmp_path)
    guard.read_stats = lambda: {}
    with pytest.raises(RuntimeError, match='incomplete allocator counters'):
        schedules.forward_backward_no_pipelining(**kw)
    assert 'release' not in order and 'finalize' not in order
    undo()


def test_selector_rejects_another_schedule(tmp_path):
    guard, training, schedules, config, undo, kw, order = harness(tmp_path)
    assert training._get_forward_backward_func() is schedules.forward_backward_no_pipelining
    schedules.forward_backward_no_pipelining = lambda **kw: None
    with pytest.raises(RuntimeError, match='unsupported forward/backward schedule'):
        training._get_forward_backward_func()
    assert not order
    undo()
