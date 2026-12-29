import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_sft.megatron.flash_next.exit_gate import FinalLatch, finish_world, validate_reports, wait_for_peer

RUN = '1234567890abcdef1234567890abcdef'


def records():
    return [dict(error=None, rank=i, local_rank=0, host=('node-a','node-b')[i], pid=2000+i,
                 starttime=3000+i, run_id=RUN, iteration=2, committed=True, skipped=False, latch_armed=True)
            for i in range(2)]


class World:
    def __init__(self, rows=None): self.rows = rows or records()
    def is_initialized(self): return True
    def get_world_size(self): return 2
    def get_rank(self): return 0
    def all_gather_object(self, out, local):
        out[:] = copy.deepcopy(self.rows)
        out[0] = local


def state():
    def operation(*args, **kwargs): return 'original'
    loader = SimpleNamespace(iteration=2, pending=(), dp_size=2, dp_rank=0, commit_update=operation)
    buffer = SimpleNamespace(loader=loader, batches=(), global_counts=None, begin_update=operation)
    optimizer = SimpleNamespace(poisoned=False, pending_global_commit=False, step=operation)
    callback = SimpleNamespace(runtime=SimpleNamespace(loader=loader, update_buffer=buffer),
         _diagnostic_final_update=dict(iteration=2, skipped=False, loss=1., grad_norm=2.),
         _cpu_optimizer_audit=SimpleNamespace(owners=[optimizer], before=None))
    context = SimpleNamespace(model=[SimpleNamespace(forward=operation)],
                 optimizer=SimpleNamespace(step=operation, optimizer=optimizer),
                 train_state=SimpleNamespace(iteration=2))
    autograd = SimpleNamespace(backward=operation, grad=operation)
    return callback, context, autograd


def test_all_final_reports_required():
    assert validate_reports(records(), run_id=RUN, stop_step=2, world=2, local_world=1)['world_size'] == 2
    for change in (lambda r:r.pop(), lambda r:r[1].update(skipped=True), lambda r:r[1].update(iteration=1),
                   lambda r:r[1].update(latch_armed=False), lambda r:r[1].update(run_id='f'*32),
                   lambda r:r[1].update(host='node-a'), lambda r:r[1].update(error='bad')):
        rows=records();change(rows)
        with pytest.raises(ValueError): validate_reports(rows, run_id=RUN, stop_step=2, world=2, local_world=1)


def test_final_latch_and_atomic_marker(tmp_path, monkeypatch):
    cb, ctx, ag = state(); latch=FinalLatch()
    monkeypatch.setenv('LOCAL_RANK','0');monkeypatch.setenv('LOCAL_WORLD_SIZE','1')
    monkeypatch.setattr('qwen_sft.megatron.flash_next.exit_gate.socket.gethostname',lambda:'node-a')
    try:
        result=finish_world(context=ctx,callback=cb,run_id=RUN,stop_step=2,distributed=World(),
                            autograd=ag,latch=latch,output=tmp_path,world=2,local_world=1)
        assert result['phase']=='ALL_RANKS_FINAL_LATCHED'
        assert json.loads((tmp_path/'exit_phase_world16.json').read_text()) == result
        for call in (ctx.optimizer.step,ctx.optimizer.optimizer.step,ctx.model[0].forward,cb.runtime.loader.commit_update,
                     cb.runtime.update_buffer.begin_update,ag.backward,ag.grad):
            with pytest.raises(RuntimeError,match='forbidden'): call()
        with pytest.raises(FileExistsError):
            from qwen_sft.megatron.flash_next.exit_gate import _publish
            _publish(tmp_path,result)
    finally: latch.restore_for_test()
    assert ctx.optimizer.step()=='original' and ag.backward()=='original'


@pytest.mark.parametrize('bad', ['skipped', 'pending', 'poisoned', 'uncommitted', 'wrong_iteration', 'nan', 'sync'])
def test_bad_local_final_state_never_publishes(tmp_path, monkeypatch, bad):
    cb,ctx,ag=state();latch=FinalLatch();monkeypatch.setenv('LOCAL_RANK','0');monkeypatch.setenv('LOCAL_WORLD_SIZE','1')
    if bad=='skipped':cb._diagnostic_final_update['skipped']=True
    if bad=='pending':cb.runtime.loader.pending=(1,)
    if bad=='poisoned':ctx.optimizer.optimizer.poisoned=True
    if bad=='uncommitted':ctx.optimizer.optimizer.pending_global_commit=True
    if bad=='wrong_iteration':ctx.train_state.iteration=1
    if bad=='nan':cb._diagnostic_final_update['grad_norm']=float('nan')
    def synchronize():
        if bad == 'sync': raise RuntimeError('injected synchronization failure')
    try:
        with pytest.raises(ValueError):
            finish_world(context=ctx,callback=cb,run_id=RUN,stop_step=2,distributed=World(),
                         autograd=ag,latch=latch,output=tmp_path,world=2,local_world=1,synchronize=synchronize)
        assert not (tmp_path/'exit_phase_world16.json').exists()
    finally:latch.restore_for_test()


def test_peer_release_is_bound_to_actual_marker(tmp_path):
    marker = tmp_path/'exit_phase_world16.json'
    marker.write_text('{"phase":"fixture"}\n')
    release = tmp_path/'exit_phase_peer.json'
    row = {'status': 'AUTHENTICATED_FINAL_PEER', 'run_id': RUN,
           'marker_sha256': hashlib.sha256(marker.read_bytes()).hexdigest()}
    release.write_text(json.dumps(row))
    wait_for_peer(tmp_path, RUN, timeout=1)
    row['marker_sha256'] = 'f'*64
    release.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='does not match'):
        wait_for_peer(tmp_path, RUN, timeout=1)
    release.unlink()
    tick = iter([0., .1, 2.])
    with pytest.raises(TimeoutError):
        wait_for_peer(tmp_path, RUN, timeout=1, clock=lambda: next(tick), sleep=lambda _: None)
