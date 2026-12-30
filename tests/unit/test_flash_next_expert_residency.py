import json
import sys
from types import ModuleType
from types import SimpleNamespace
import weakref

import pytest
import torch

from qwen_sft.megatron.flash_next.expert_residency import (
    ResidencyController, _assert_clean, _inspect_adapter, agree_diagnostic_residency,
    install_expert_residency, parse_residency,
)


class FakeGroup:
    def __init__(self,owner):
        self._owning_module=weakref.ref(owner)
        self.shard=torch.nn.Parameter(torch.tensor([1.]))
        self.full=torch.nn.Parameter(torch.tensor([1.]))
        self.fsdp_parameters=(SimpleNamespace(fqns=('weight',),sharded=self.shard,unsharded=self.full),)
        self._unshard_events={}
        self._model_weight_is_stale=False
        self._unsharded_model_weight=SimpleNamespace(is_allocated=False)
        owner.register_parameter('weight',self.shard)
    def _allgather_model_weight(self):
        with torch.no_grad():self.full.copy_(self.shard)
        self._unsharded_model_weight.is_allocated=True
    def unshard_parameters(self):
        if self._unshard_events:return  # native cached-event path does not bind
        self._allgather_model_weight()
        event=object();self._unshard_events={'FORWARD':event,'BACKWARD':event}
        self.bind_unsharded_parameters()
    def release_unsharded_storage(self):
        self._unshard_events.clear();self._unsharded_model_weight.is_allocated=False
    def wait_for_unshard(self):pass
    def bind_sharded_parameters(self):self._owning_module()._parameters['weight']=self.shard
    def bind_unsharded_parameters(self):self._owning_module()._parameters['weight']=self.full


class FakeModule(torch.nn.Module):
    def __init__(self):
        super().__init__();self.phase=SimpleNamespace(name='RESTING')
        self._parameter_groups=(FakeGroup(self),)
        self.register_forward_pre_hook(lambda _m,_args:self.unshard(),prepend=False)
    def unshard(self):
        self._parameter_groups[0].unshard_parameters()
    def bind_sharded_parameters(self):self._parameter_groups[0].bind_sharded_parameters()
    def reshard(self):
        g=self._parameter_groups[0];g.bind_sharded_parameters();g.release_unsharded_storage()
    def forward(self,x):return x*self.weight


class FakeContext:
    def __init__(self,module):
        self.module=module;self.finishes=0;self.edges=0
        self.gradient_finalization_mode=SimpleNamespace(name='REDUCE_INNER_ONLY')
        self.allgather_stream=SimpleNamespace(wait_stream=self.record_edge)
    def record_edge(self,_stream):self.edges+=1
    def current_stream(self):return 'compute'
    def finish_grad_sync(self):self.finishes+=1;self.module.reshard()


class FakeOptimizer:
    def __init__(self,module):self.module=module;self.updates=0
    def step(self):
        with torch.no_grad():self.module._parameter_groups[0].shard.add_(1.)
        self.updates+=1
        return True,1.,0


def microbatches(module,context,optimizer):
    outputs=[]
    for mb in range(4):
        context.gradient_finalization_mode.name='REDUCE_OUTER' if mb==3 else 'REDUCE_INNER_ONLY'
        module.phase.name='FORWARD';outputs.append(float(module(torch.tensor([1.])).item()));module.reshard()
        module.phase.name='BACKWARD';module.unshard();module.reshard()
    module.phase.name='RESTING';context.finish_grad_sync();optimizer.step()
    return outputs


def test_default_off_and_strict_one_layer_choices():
    assert parse_residency(None) is None
    assert parse_residency('observe:0')==('observe',0)
    assert parse_residency('hold:1')==('hold',1)
    assert parse_residency('hold:47')==('hold',47)
    for invalid in ('','off','hold','hold:-1','hold:48','hold:00','hold:0,1','hold:0 ','hold:1.0',1):
        with pytest.raises(ValueError):parse_residency(invalid)


@pytest.mark.parametrize('mode,expected_calls,expected_suppressed', [('observe',8,0),('hold',1,8)])
def test_four_microbatches_and_next_update_refresh(tmp_path,mode,expected_calls,expected_suppressed):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode=mode,layer=0,rank=0,out=tmp_path).install()
    try:
        assert microbatches(m,c,o)==[1.]*4
        _assert_clean(m)
        assert microbatches(m,c,o)==[2.]*4  # next step cannot reuse stale full weights
        _assert_clean(m)
        rows=[json.loads(line) for line in (tmp_path/'expert_residency/rank_00000.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==[1,2]
        assert [r['group_allgather_calls'] for r in rows]==[expected_calls]*2
        assert [r['suppressed_reshards'] for r in rows]==[expected_suppressed]*2
        assert [r['backward_reshards'] for r in rows]==[4,4]
        assert o.updates==2 and c.finishes==2
        assert c.edges==(16 if mode=='hold' else 0)
    finally:s.undo()
    assert 'reshard' not in vars(m) and 'step' not in vars(o) and 'finish_grad_sync' not in vars(c)


def test_optimizer_rejects_unflushed_resident_parameters(tmp_path):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode='hold',layer=1,rank=0,out=tmp_path).install()
    try:
        m.phase.name='FORWARD';m(torch.tensor([1.]));m.reshard()
        with pytest.raises(RuntimeError,match='before expert unit was finalized'):o.step()
        assert o.updates==0
    finally:s.undo()


def test_prefetched_unit_is_reused_and_duplicate_finish_rejected(tmp_path):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode='hold',layer=0,rank=0,out=tmp_path).install()
    try:
        m.unshard()  # emulate an earlier unit prefetching this one
        for mb in range(4):
            c.gradient_finalization_mode.name='REDUCE_OUTER' if mb==3 else 'REDUCE_INNER_ONLY'
            m.phase.name='FORWARD';m(torch.tensor([1.]));m.reshard()
            m.phase.name='BACKWARD';m.unshard();m.reshard()
        m.phase.name='RESTING';c.finish_grad_sync()
        with pytest.raises(RuntimeError,match='unexpected expert residency finalization'):c.finish_grad_sync()
        o.step()
        row=json.loads((tmp_path/'expert_residency/rank_00000.jsonl').read_text())
        assert row['group_allgather_calls']==1 and row['clean_before_optimizer']
    finally:s.undo()


def test_repeated_prefetch_then_reentry_rebinds_full_until_ga_boundary(tmp_path):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode='hold',layer=0,rank=0,out=tmp_path).install()
    try:
        for mb in range(4):
            c.gradient_finalization_mode.name='REDUCE_OUTER' if mb==3 else 'REDUCE_INNER_ONLY'
            m.phase.name='FORWARD';m.unshard()  # simulated look-ahead prefetch
            assert m(torch.tensor([1.])).item()==1.
            m.reshard()
            assert m.weight is m._parameter_groups[0].shard
            m.phase.name='BACKWARD';m.unshard();m.unshard()  # prefetch + re-entry
            assert m.weight is m._parameter_groups[0].full
            m.reshard()
        m.phase.name='RESTING';c.finish_grad_sync()
        with pytest.raises(RuntimeError,match='outside an active update'):m.unshard()
        o.step()
        row=json.loads((tmp_path/'expert_residency/rank_00000.jsonl').read_text())
        assert row['group_allgather_calls']==1 and row['suppressed_reshards']==8
    finally:s.undo()


def test_failed_finalization_poison_prevents_optimizer(tmp_path):
    class BrokenContext(FakeContext):
        def finish_grad_sync(self):raise RuntimeError('injected finalization failure')
    m=FakeModule();c=BrokenContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode='hold',layer=0,rank=0,out=tmp_path).install()
    try:
        for mb in range(4):
            c.gradient_finalization_mode.name='REDUCE_OUTER' if mb==3 else 'REDUCE_INNER_ONLY'
            m.phase.name='FORWARD';m(torch.tensor([1.]));m.reshard()
            m.phase.name='BACKWARD';m.unshard();m.reshard()
        m.phase.name='RESTING'
        with pytest.raises(RuntimeError,match='injected'):c.finish_grad_sync()
        with pytest.raises(RuntimeError,match='before expert unit was finalized'):o.step()
        assert o.updates==0
    finally:s.undo()


def test_early_finish_poison_blocks_optimizer(tmp_path):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode='hold',layer=0,rank=0,out=tmp_path).install()
    try:
        m.phase.name='FORWARD';m(torch.tensor([1.]));m.reshard()
        m.phase.name='BACKWARD';m.unshard();m.reshard();m.phase.name='RESTING'
        with pytest.raises(RuntimeError,match='expected 4 backward completions'):
            c.finish_grad_sync()
        assert c.finishes==0
        with pytest.raises(RuntimeError,match='before expert unit was finalized'):o.step()
        assert o.updates==0
    finally:s.undo()


@pytest.mark.parametrize('mode', ['observe','hold'])
@pytest.mark.parametrize('wrong_at', [0, 3])
def test_wrong_microbatch_reduction_mode_poison_blocks_step(tmp_path,mode,wrong_at):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode=mode,layer=0,rank=0,out=tmp_path).install()
    try:
        for mb in range(wrong_at+1):
            c.gradient_finalization_mode.name=('REDUCE_OUTER' if mb==3 else 'REDUCE_INNER_ONLY')
            if mb==wrong_at:
                c.gradient_finalization_mode.name=('REDUCE_INNER_ONLY' if mb==3 else 'REDUCE_OUTER')
            m.phase.name='FORWARD';m(torch.tensor([1.]));m.reshard()
            m.phase.name='BACKWARD';m.unshard()
            if mb==wrong_at:
                with pytest.raises(RuntimeError,match='gradient finalization mode mismatch'):m.reshard()
            else:m.reshard()
        with pytest.raises(RuntimeError,match='before expert unit was finalized'):o.step()
        assert o.updates==0
    finally:s.undo()


def test_corrupted_event_or_binding_is_rejected(tmp_path):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode='hold',layer=0,rank=0,out=tmp_path).install()
    try:
        m.phase.name='FORWARD';m(torch.tensor([1.]));m._parameter_groups[0]._unshard_events.pop('BACKWARD')
        with pytest.raises(RuntimeError,match='one shared, live BF16'):m.reshard()
    finally:s.undo()


@pytest.mark.parametrize('fault',['different_events','stale_weight','missing_storage'])
def test_cached_unshard_rejects_stale_or_invalid_buffer(tmp_path,fault):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    s=ResidencyController(m,c,o,mode='hold',layer=0,rank=0,out=tmp_path).install()
    try:
        m.phase.name='FORWARD';m(torch.tensor([1.]));m.reshard()
        group=m._parameter_groups[0]
        if fault=='different_events':group._unshard_events['BACKWARD']=object()
        elif fault=='stale_weight':group._model_weight_is_stale=True
        else:group._unsharded_model_weight.is_allocated=False
        with pytest.raises(RuntimeError,match='one shared, live BF16'):m.unshard()
        with pytest.raises(RuntimeError,match='before expert unit was finalized'):o.step()
        assert o.updates==0
    finally:s.undo()


def test_mixed_mode_world_rejected(monkeypatch):
    def gather(out,record):
        out[:]=[record,{'rank':1,'option':None,'error':None}]
    monkeypatch.setattr('qwen_sft.megatron.flash_next.expert_residency.dist.all_gather_object',gather)
    with pytest.raises(RuntimeError,match='mode differs'):
        agree_diagnostic_residency({'QWEN_FLASH_EXPERT_RESIDENCY':'hold:0'},rank=0,world_size=2)


def test_failed_peer_preflight_does_not_mutate_local_model(monkeypatch,tmp_path):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    def inspect(*_args,**_kwargs):return m,c,{'name':'unit','elements':1,'groups':[]}
    def gather(out,record):
        out[:]=[record,{'rank':1,'mode':'hold','layer':0,'metadata':None,'error':'bad peer'}]
    monkeypatch.setattr('qwen_sft.megatron.flash_next.expert_residency.dist.all_gather_object',gather)
    with pytest.raises(RuntimeError,match='WORLD preflight failed'):
        install_expert_residency(m,o,mode='hold',layer=0,rank=0,world_size=2,out=tmp_path,inspect=inspect)
    assert 'reshard' not in vars(m) and 'step' not in vars(o) and 'finish_grad_sync' not in vars(c)


def test_partial_install_failure_rolls_back(monkeypatch,tmp_path):
    m=FakeModule();c=FakeContext(m);o=FakeOptimizer(m)
    def inspect(*_args,**_kwargs):return m,c,{'name':'unit','elements':1,'groups':[]}
    original_register=m.register_forward_pre_hook
    def fail(*_args,**_kwargs):raise RuntimeError('injected hook failure')
    monkeypatch.setattr(m,'register_forward_pre_hook',fail)
    def gather(out,record):
        if isinstance(record,dict):out[:]=[record,{**record,'rank':1}]
        else:out[:]=[record,None]
    monkeypatch.setattr('qwen_sft.megatron.flash_next.expert_residency.dist.all_gather_object',gather)
    with pytest.raises(RuntimeError,match='WORLD install failed'):
        install_expert_residency(m,o,mode='hold',layer=0,rank=0,world_size=2,out=tmp_path,inspect=inspect)
    assert 'reshard' not in vars(m) and 'step' not in vars(o) and 'finish_grad_sync' not in vars(c)
    assert '_allgather_model_weight' not in vars(m._parameter_groups[0])
    assert 'unshard_parameters' not in vars(m._parameter_groups[0])


def test_pinned_adapter_inspection_rejects_unsafe_unit(monkeypatch):
    class FakeFsdp:
        def pre_forward(self):pass
        def post_forward(self):pass
        def pre_backward(self):pass
        def post_backward(self):pass
        def unshard(self):pass
        def reshard(self):pass
        def is_root(self):return False
        def bind_sharded_parameters(self):pass
        def _prefetch_parameter_groups(self):pass
        def release_unsharded_storage(self):pass
        def _release_unsharded_storage(self):pass
    class FakeAdapter:pass
    class FakeDBuffer:
        def __init__(self):
            self.placements=[SimpleNamespace(is_shard=lambda:True)]
            self.dtype=torch.bfloat16;self.is_allocated=False
            self.local_buffer=torch.empty(100,dtype=torch.bfloat16)
        def is_alias_of(self,_value):return False
    class Unit(FakeFsdp,FakeModule):pass
    m=Unit();c=FakeContext(m);o=FakeOptimizer(m);m.context=c
    m._has_delayed_weight_gradients=False;m.num_parameter_elements=100
    m._schedule_policy=SimpleNamespace(register_hooks=True)
    c.autograd_completes_execution=False;c.gradient_finalization_mode=SimpleNamespace(name='REDUCE_OUTER')
    c.prefetch_order=SimpleNamespace(name='RECORDED');c.use_symmetric_memory=False;c._module_names={m:'unit'}
    g=m._parameter_groups[0];g.dtype=torch.bfloat16;g.requires_grad=True
    g.mesh=SimpleNamespace(mesh=torch.tensor([0,8]))
    g.model_weight=FakeDBuffer();g._unsharded_model_weight=FakeDBuffer()
    class Wrapped(FakeAdapter):
        config=SimpleNamespace(fp8=None,fp4=None,moe_router_topk=10,tensor_model_parallel_size=1,
                               pipeline_model_parallel_size=1,context_parallel_size=1,
                               expert_model_parallel_size=8)
        module=SimpleNamespace(context=c,is_root=lambda:True)
        def named_modules(self):return [('module.language_model.decoder.layers.0.mlp.experts',m)]
    mod=ModuleType('megatron.core.distributed.fsdp.mcore_adapter_v2')
    mod.FullyShardedDataParallelV2=FakeAdapter
    internal=ModuleType('megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module')
    internal.FsdpModule=FakeFsdp
    cm=ModuleType('megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.context');cm.FsdpContext=FakeContext
    gm=ModuleType('megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group')
    gm.FsdpParameterGroup=FakeGroup;gm.DBuffer=FakeDBuffer
    monkeypatch.setitem(sys.modules,mod.__name__,mod);monkeypatch.setitem(sys.modules,internal.__name__,internal)
    monkeypatch.setitem(sys.modules,cm.__name__,cm);monkeypatch.setitem(sys.modules,gm.__name__,gm)
    monkeypatch.setattr('qwen_sft.megatron.flash_next.expert_residency._verify_pinned_lifecycle',lambda:{'pinned':'ok'})
    wrapped=Wrapped()
    module,context,metadata=_inspect_adapter(wrapped,o,0,rank=0,world_size=16)
    assert module is m and context is c and metadata['gathered_bf16_bytes']==200
    assert metadata['gather_buffer_bytes']==200
    g._unsharded_model_weight.local_buffer=torch.empty(400_000_000,dtype=torch.bfloat16,device='meta')
    with pytest.raises(RuntimeError,match='exceeds diagnostic byte cap'):
        _inspect_adapter(wrapped,o,0,rank=0,world_size=16)
    g._unsharded_model_weight.local_buffer=torch.empty(100,dtype=torch.bfloat16)
    wrapped.config.fp8='enabled'
    with pytest.raises(ValueError,match='BF16'):_inspect_adapter(wrapped,o,0,rank=0,world_size=16)
    wrapped.config.fp8=None;g.mesh.mesh=torch.tensor([0,1])
    with pytest.raises(RuntimeError,match='EDP2'):_inspect_adapter(wrapped,o,0,rank=0,world_size=16)
    g.mesh.mesh=torch.tensor([0,8]);m._has_delayed_weight_gradients=True
    with pytest.raises(RuntimeError,match='delayed'):_inspect_adapter(wrapped,o,0,rank=0,world_size=16)
