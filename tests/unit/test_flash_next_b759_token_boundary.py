"""CPU simulation of the actual pinned finalizer function body, never GPU proof."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tools import flash_next_b759_install as installation
from tools import flash_next_b759_pinned_finalizer as patch
from tools.flash_next_b759_token_boundary import Boundary

PINNED = Path('/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training/outputs/flash-next.bbCEKuZ4/meta/qwen4-kickoff-megatron/megatron/core/distributed/finalize_model_grads.py')


def pinned_function():
    source = PINNED.read_bytes()
    assert hashlib.sha256(source).hexdigest() == patch.PINNED
    text = source.decode()
    assert text.count(patch.OLD) == 1
    tree = ast.parse(text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'finalize_model_grads')
    return ast.get_source_segment(text, fn)


def harness(tmp_path, monkeypatch, mode):
    calls=[]
    class CUDA:
        def synchronize(self):calls.append(('sync',))
        def empty_cache(self):calls.append(('empty_cache',))
        def mem_get_info(self):return 20,100
        def memory_allocated(self):return 30
        def memory_reserved(self):return 40
        def memory_stats(self):return {'active_bytes.all.current':30,'inactive_split_bytes.all.current':3,
                                       'num_alloc_retries':2,'num_ooms':0}
    group=object()
    class Dist:
        def broadcast(self, val, *, src, group):calls.append(('broadcast',group,src))
        def all_reduce(self, val, *, group):calls.append(('all_reduce',group));val.mul_(2)
    fake_torch=SimpleNamespace(cuda=CUDA(),distributed=Dist(),clamp=torch.clamp)
    config=SimpleNamespace(timers=None,gtp_weight_remat_size=1,expert_gtp_weight_remat_size=1,
                           calculate_per_token_loss=True,moe_router_enable_expert_bias=False,
                           moe_router_load_balancing_type='none')
    class FakeFSDP:pass
    class Model(FakeFSDP):
        def __init__(self):
            self.grad=12.0
            self.module=SimpleNamespace(context=SimpleNamespace(post_backward=lambda:calls.append(('post_backward',))))
        def finish_grad_sync(self, **kwargs):calls.append(('finish_grad_sync',kwargs['force_all_reduce']))
        def scale_gradients(self, scaling):calls.append(('scale',float(scaling)));self.grad*=float(scaling)
    def hook(name):
        def call(*args,**kwargs):calls.append((name,))
        return call
    scope=ModuleType('_b759_cpu_finalizer_scope')
    values={'get_model_config':lambda _:config,'FullyShardedDataParallelV2':FakeFSDP,
            'torch':fake_torch,'get_pp_last_rank':lambda _group:0}
    for name in ('_allreduce_conditional_embedding_grads','_allreduce_non_tensor_model_parallel_grads',
                 '_allreduce_replicated_grads_over_gtp_remat_group','_allreduce_word_embedding_grads',
                 '_allreduce_position_embedding_grads','reset_model_temporary_tensors'):
        values[name]=hook(name)
    for name,val in values.items():setattr(scope,name,val)
    scope.__all__=list(values)
    monkeypatch.setitem(sys.modules,scope.__name__,scope)
    body=pinned_function()
    source='from __future__ import annotations\nfrom _b759_cpu_finalizer_scope import *\n'+body+'\n'
    module_path=tmp_path/'finalize.py';module_path.write_text(source)
    monkeypatch.setattr(patch,'PINNED',hashlib.sha256(source.encode()).hexdigest())
    base=ModuleType('fake_finalizer');base.__file__=str(module_path);base.__package__=''
    exec(compile(source,str(module_path),'exec'),base.__dict__)
    out=tmp_path/'output';out.mkdir()
    boundary=Boundary(mode=mode,rank=0,out=out,torch_api=fake_torch,diagnostic=True,
                      local_output=True,no_save=True,ce_rows=64)
    candidate=patch.isolated_function(base,boundary)
    pg=SimpleNamespace(tp=object(),pp=object(),embd=None,pos_embd=None,dp_cp=group)
    return calls,Model,base.finalize_model_grads,candidate,boundary,pg


@pytest.mark.parametrize('mode',['observe','reclaim'])
def test_pinned_body_preserves_finalize_and_collective_order(tmp_path,monkeypatch,mode):
    calls,Model,base,candidate,boundary,pg=harness(tmp_path,monkeypatch,mode)
    base_model=Model();base([base_model],torch.tensor(3),pg_collection=pg,force_all_reduce=True)
    original=list(calls);calls.clear()
    actual_model=Model();candidate([actual_model],torch.tensor(3),pg_collection=pg,force_all_reduce=True)
    extra={'sync','empty_cache'}
    assert [c for c in calls if c[0] not in extra]==original
    assert base_model.grad==actual_model.grad
    assert base_model.grad==12.0*float(1.0/torch.tensor(6))
    assert [c[0] for c in calls].count('empty_cache')==(1 if mode=='reclaim' else 0)
    assert calls.index(('finish_grad_sync',True)) < calls.index(('broadcast',pg.pp,0))
    assert calls.index(('broadcast',pg.pp,0)) < calls.index(('all_reduce',pg.dp_cp)) < next(i for i,c in enumerate(calls) if c[0]=='scale')
    if mode=='reclaim':
        assert calls.index(('broadcast',pg.pp,0)) < calls.index(('empty_cache',)) < calls.index(('all_reduce',pg.dp_cp))
    boundary.close()
    row=json.loads((tmp_path/'output/boundary-rank-00000.jsonl').read_text())
    assert row['status']=='PASS' and row['group_is_dense_dp_cp'] is True


def test_finalizer_source_contract_rejects_drift(tmp_path,monkeypatch):
    source='def finalize_model_grads():\n    pass\n'
    p=tmp_path/'bad.py';p.write_text(source)
    module=ModuleType('bad');module.__file__=str(p);module.__package__=''
    with pytest.raises(ValueError,match='source mismatch'):patch.isolated_function(module,lambda *_:None)
    monkeypatch.setattr(patch,'PINNED',hashlib.sha256(source.encode()).hexdigest())
    with pytest.raises(ValueError,match='unique token'):patch.isolated_function(module,lambda *_:None)


def test_installer_requires_actual_config_binding_and_restores():
    original=lambda *args,**kwargs:'stepped'
    training=SimpleNamespace(train_step=original,finalize_model_grads=lambda:None)
    old_finalizer=training.finalize_model_grads
    finalizer=lambda *_:None
    candidate,undo=installation.install(training,object(),lambda *_:None,lambda *_:finalizer)
    with pytest.raises(RuntimeError,match='not bound'):
        training.train_step(config=SimpleNamespace(finalize_model_grads_func=old_finalizer))
    assert training.train_step(config=SimpleNamespace(finalize_model_grads_func=candidate))=='stepped'
    with pytest.raises(RuntimeError,match='already installed'):
        installation.install(training,object(),lambda *_:None,lambda *_:finalizer)
    undo()
    assert training.train_step is original and training.finalize_model_grads is old_finalizer


def test_boundary_collective_exception_preserves_exception_and_failure_log(tmp_path,monkeypatch):
    calls,Model,base,candidate,boundary,pg=harness(tmp_path,monkeypatch,'reclaim')
    expected=RuntimeError('injected collective failure')
    def fail(*_args,**_kwargs):raise expected
    boundary.torch.distributed.all_reduce=fail
    with pytest.raises(RuntimeError) as caught:
        candidate([Model()],torch.tensor(3),pg_collection=pg)
    assert caught.value is expected
    assert not any(c[0]=='scale' for c in calls)
    boundary.close()
    row=json.loads((tmp_path/'output/boundary-rank-00000.jsonl').read_text())
    assert row['status']=='FAIL' and row['error_type']=='RuntimeError'


@pytest.mark.parametrize('field', ['diagnostic','local_output','no_save','ce_rows'])
def test_boundary_refuses_unguarded_reclaim(tmp_path,field):
    args=dict(mode='reclaim',rank=0,out=tmp_path,torch_api=object(),diagnostic=True,
              local_output=True,no_save=True,ce_rows=64)
    args[field]=False if field!='ce_rows' else 32
    with pytest.raises(ValueError,match='node-local no-save CE64 diagnostic'):
        Boundary(**args)
