from types import SimpleNamespace
import sys
import types
import pytest
import torch
from qwen_sft.megatron.fsdp import _ParameterOnlyResidencyGuard


class Unit:
    def __init__(self):self.events=[]
    def set_requires_gradient_sync(self,value,recurse):self.events.append(('sync',value,recurse))
    def set_reshard_after_backward(self,value,recurse):self.events.append(('reshard',value,recurse))


@pytest.fixture
def ga4(monkeypatch):
    module=types.ModuleType('megatron.core.num_microbatches_calculator')
    module.get_num_microbatches=lambda:4
    monkeypatch.setitem(sys.modules,'megatron',types.ModuleType('megatron'))
    monkeypatch.setitem(sys.modules,'megatron.core',types.ModuleType('megatron.core'))
    monkeypatch.setitem(sys.modules,'megatron.core.num_microbatches_calculator',module)


def one(guard,model):
    guard.before(model,())
    x=torch.tensor(1.,requires_grad=True);out=x*x
    guard.after(model,(),out);out.backward()


def test_complete_ga4_and_partial_step_fail_closed(ga4):
    u=Unit();g=_ParameterOnlyResidencyGuard(u);m=SimpleNamespace(training=True)
    for _ in range(4):one(g,m)
    g.check_step();g.finish_step()
    assert [v for op,v,_ in u.events if op=='sync']==[True]*4
    assert [v for op,v,_ in u.events if op=='reshard']==[False,False,False,True]
    one(g,m)
    with pytest.raises(RuntimeError,match='before complete GA4'):g.check_step()
    with pytest.raises(RuntimeError,match='previous sequence failed'):one(g,m)


def test_no_backward_and_forward_failure_poison_state(ga4):
    m=SimpleNamespace(training=True)
    g=_ParameterOnlyResidencyGuard(Unit());g.before(m,())
    x=torch.tensor(1.,requires_grad=True);g.after(m,(),x*x)
    with pytest.raises(RuntimeError,match='no completed backward'):g.before(m,())
    g=_ParameterOnlyResidencyGuard(Unit());g.before(m,())
    with pytest.raises(RuntimeError,match='forward failed'):g.after(m,(),None)
    with pytest.raises(RuntimeError,match='previous sequence failed'):g.before(m,())


def test_eval_no_grad_and_unexpected_outputs_are_rejected(ga4):
    m=SimpleNamespace(training=True)
    g=_ParameterOnlyResidencyGuard(Unit())
    with torch.no_grad():
        with pytest.raises(RuntimeError,match='eval/no_grad'):g.before(m,())
    with pytest.raises(RuntimeError,match='previous sequence failed'):g.before(m,())
    g=_ParameterOnlyResidencyGuard(Unit());m.training=False
    with pytest.raises(RuntimeError,match='eval/no_grad'):g.before(m,())
    g=_ParameterOnlyResidencyGuard(Unit());m.training=True;g.before(m,())
    with pytest.raises(RuntimeError,match='one differentiable scalar'):g.after(m,(),torch.ones(2,requires_grad=True))


def test_zero_microbatch_and_repeated_optimizer_steps_are_rejected(ga4):
    m=SimpleNamespace(training=True)
    g=_ParameterOnlyResidencyGuard(Unit())
    opt=torch.optim.SGD([torch.nn.Parameter(torch.tensor(1.))],lr=.1)
    opt.register_step_pre_hook(g.check_step);opt.register_step_post_hook(g.finish_step)
    with pytest.raises(RuntimeError,match='before complete GA4'):opt.step()
    g=_ParameterOnlyResidencyGuard(Unit())
    opt=torch.optim.SGD([torch.nn.Parameter(torch.tensor(1.))],lr=.1)
    opt.register_step_pre_hook(g.check_step);opt.register_step_post_hook(g.finish_step)
    for _ in range(4):one(g,m)
    opt.step()
    with pytest.raises(RuntimeError,match='before complete GA4'):opt.step()


def test_missing_or_failed_optimizer_step_poison_sequence(ga4):
    m=SimpleNamespace(training=True);g=_ParameterOnlyResidencyGuard(Unit())
    for _ in range(4):one(g,m)
    with pytest.raises(RuntimeError,match='must be consumed'):one(g,m)
    class Exploding(torch.optim.SGD):
        def step(self,closure=None):raise RuntimeError('optimizer failure')
    g=_ParameterOnlyResidencyGuard(Unit())
    opt=Exploding([torch.nn.Parameter(torch.tensor(1.))],lr=.1)
    opt.register_step_pre_hook(g.check_step);opt.register_step_post_hook(g.finish_step)
    for _ in range(4):one(g,m)
    with pytest.raises(RuntimeError,match='optimizer failure'):opt.step()
    with pytest.raises(RuntimeError,match='did not complete'):one(g,m)
