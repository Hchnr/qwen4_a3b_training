from types import SimpleNamespace
import pytest
import torch
from qwen_sft.megatron.fsdp import _ParameterOnlyResidencyGuard
from qwen_sft.megatron.head_residency_integration import _OptimizerTransaction


class Unit:
    def set_requires_gradient_sync(self,*_args,**_kwargs):pass
    def set_reshard_after_backward(self,*_args,**_kwargs):pass
    def zero_grad(self,*_args,**_kwargs):pass


class Raw:
    def __init__(self):self.steps=0;self.zeroes=0
    def step(self):self.steps+=1
    def zero_grad(self,*_a,**_k):self.zeroes+=1


class Child:
    def __init__(self,raw):self.optimizer=raw
    def zero_grad(self,*_a,**_k):self.optimizer.zero_grad()
    def prepare_grads(self):return False
    def step_with_ready_grads(self):self.optimizer.step();return True
    def step(self):raise AssertionError('child step should not be called')


class Outer:
    def __init__(self,child):self.child=child;self.success=True;self.throw=False;self.norm=1.
    def zero_grad(self):self.child.zero_grad()
    def prepare_grads(self):return self.child.prepare_grads()
    def get_grad_norm(self):return self.norm
    def step_with_ready_grads(self):return self.child.step_with_ready_grads()
    def step(self):
        self.prepare_grads();self.get_grad_norm()
        if self.throw:raise RuntimeError('injected failure')
        if self.success:self.step_with_ready_grads()
        return self.success,1.0,0


class Model(torch.nn.Module):
    def __init__(self):super().__init__();self.module=torch.nn.Sequential(torch.nn.Linear(1,1))
    def zero_grad_buffer(self):pass


def build():
    g=_ParameterOnlyResidencyGuard(Unit());raw=Raw();child=Child(raw);outer=Outer(child);model=Model()
    tx=_OptimizerTransaction(g,model,outer,child,raw)
    return g,raw,child,outer,model,tx


def micro(g,monkeypatch):
    import sys,types
    module=types.ModuleType('megatron.core.num_microbatches_calculator');module.get_num_microbatches=lambda:4
    monkeypatch.setitem(sys.modules,'megatron',types.ModuleType('megatron'))
    monkeypatch.setitem(sys.modules,'megatron.core',types.ModuleType('megatron.core'))
    monkeypatch.setitem(sys.modules,'megatron.core.num_microbatches_calculator',module)
    g.before(SimpleNamespace(training=True),());x=torch.tensor(1.,requires_grad=True);out=x*x
    g.after(None,(),out);out.backward()


def begin(model,outer):model.zero_grad_buffer();outer.zero_grad()


def test_complete_outer_chain_and_scope_poison(monkeypatch):
    g,raw,child,outer,model,tx=build();begin(model,outer)
    for _ in range(4):micro(g,monkeypatch)
    assert outer.step()==(True,1.0,0)
    assert raw.steps==1 and not g.ready and not g.in_step
    tx.check_train_step_result(({},False,False,False,0,None,None,0,None,4))
    begin(model,outer)
    tx.close()
    with pytest.raises(RuntimeError,match='closed or failed'):outer.zero_grad()


@pytest.mark.parametrize('action',('outer_zero','buffer_zero','child_zero','raw_zero','raw_step','child_step','outer_phase','model_zero','root_zero','child_module_zero'))
def test_partial_or_direct_bypass_is_rejected(monkeypatch,action):
    g,raw,child,outer,model,tx=build();begin(model,outer);micro(g,monkeypatch)
    calls={'outer_zero':outer.zero_grad,'buffer_zero':model.zero_grad_buffer,'child_zero':child.zero_grad,
           'raw_zero':raw.zero_grad,'raw_step':raw.step,'child_step':child.step,
           'outer_phase':outer.prepare_grads,'model_zero':model.zero_grad,'root_zero':model.module.zero_grad,
           'child_module_zero':model.module[0].zero_grad}
    with pytest.raises(RuntimeError):calls[action]()
    assert g.failed


def test_zero_or_duplicate_step_and_partial_ga_fail_closed(monkeypatch):
    g,raw,child,outer,model,tx=build();begin(model,outer)
    with pytest.raises(RuntimeError,match='before complete GA4'):outer.step()
    assert g.failed and raw.steps==0
    g,raw,child,outer,model,tx=build();begin(model,outer)
    for _ in range(4):micro(g,monkeypatch)
    outer.step()
    with pytest.raises(RuntimeError,match='before zero_grad'):outer.step()
    assert raw.steps==1


@pytest.mark.parametrize('mode',('skip','exception'))
def test_skipped_or_exceptional_step_poison_model(monkeypatch,mode):
    g,raw,child,outer,model,tx=build();begin(model,outer)
    for _ in range(4):micro(g,monkeypatch)
    if mode=='skip':outer.success=False
    else:outer.throw=True
    with pytest.raises(RuntimeError):outer.step()
    assert g.failed and raw.steps==0
    with pytest.raises(RuntimeError):model.zero_grad_buffer()


def test_rerun_checkpoint_and_exit_results_fail_closed():
    for bad in (({},True,False,False,0,None,None,0,None,4),
                ({},False,True,False,0,None,None,0,None,4),
                ({},False,False,True,0,None,None,0,None,4)):
        g,raw,child,outer,model,tx=build()
        with pytest.raises(RuntimeError,match='rerun, skip, checkpoint, exit'):tx.check_train_step_result(bad)
        assert g.failed


def test_rejects_all_diagnostic_saves_validation_rerun_and_untrusted_callbacks(monkeypatch):
    import sys,types
    from qwen_sft.megatron.head_residency_integration import validate_runtime_paths
    callbacks=types.ModuleType('qwen_sft.megatron.callbacks')
    class ActionTrainCallback:pass
    callbacks.ActionTrainCallback=ActionTrainCallback
    monkeypatch.setitem(sys.modules,'qwen_sft.megatron.callbacks',callbacks)
    values={'save':None,'load':None,'save_interval':24,'save_params_interval':None,
            'save_activations_interval':None,'save_tokens_per_expert_interval':None,
            'save_wgrads_interval':None,'save_dgrads_interval':None,
            'save_retain_interval':None,'non_persistent_save_interval':None,'ckpt_convert_save':None}
    def config():
        return SimpleNamespace(checkpoint=SimpleNamespace(**values),validation=SimpleNamespace(eval_iters=0),
                               rerun_state_machine=SimpleNamespace(rerun_mode='disabled'))
    ok=config();validate_runtime_paths(ok,[ActionTrainCallback()])
    for name in ('save_params_interval','save_activations_interval','save_tokens_per_expert_interval',
                 'save_wgrads_interval','save_dgrads_interval','save_retain_interval','non_persistent_save_interval'):
        bad=config();setattr(bad.checkpoint,name,1)
        with pytest.raises(ValueError,match=name):validate_runtime_paths(bad,[ActionTrainCallback()])
    for name in ('save','load','ckpt_convert_save'):
        bad=config();setattr(bad.checkpoint,name,'/tmp/disallowed')
        with pytest.raises(ValueError):validate_runtime_paths(bad,[ActionTrainCallback()])
    bad=config();bad.validation.eval_iters=1
    with pytest.raises(ValueError,match='validation'):validate_runtime_paths(bad,[ActionTrainCallback()])
    bad=config();bad.rerun_state_machine.rerun_mode='validate_results'
    with pytest.raises(ValueError,match='rerun'):validate_runtime_paths(bad,[ActionTrainCallback()])
    with pytest.raises(ValueError,match='reviewed'):validate_runtime_paths(ok,[object()])


def test_nonfinite_gradient_norm_stops_before_inner_step(monkeypatch):
    for bad_norm in (float('nan'),float('inf')):
        g,raw,child,outer,model,tx=build();begin(model,outer)
        for _ in range(4):micro(g,monkeypatch)
        outer.norm=bad_norm
        with pytest.raises(RuntimeError,match='nonfinite gradient norm'):outer.step()
        assert raw.steps==0 and g.failed
