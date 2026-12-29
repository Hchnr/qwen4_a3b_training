"""Real pinned FSDP2 + optimizer object setup binding; no actual train loop or TE kernel."""
from contextlib import ExitStack, contextmanager
from datetime import timedelta
import os
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder=nn.Module();self.decoder.layers=nn.Sequential(nn.Linear(1,1,bias=False))
        self.output_layer=nn.Linear(1,1,bias=False)
        self.share_embeddings_and_output_weights=False


class Root(nn.Module):
    def __init__(self):
        super().__init__();self.language_model=Language();self._fsdp_modules={nn.Linear}
    def forward(self,x):return self.language_model.output_layer(self.language_model.decoder.layers(x)).sum()


@contextmanager
def make_objects(mode):
    import torch.distributed as dist
    from megatron.core import optimizer
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from transformer_engine.pytorch.optimizers import fused_adam
    from qwen_sft.megatron.fsdp import _torch_fsdp2_adam_storage,_torch_fsdp2_dense_schedule
    with ExitStack() as stack:
        stack.enter_context(patch('megatron.core.num_microbatches_calculator.get_num_microbatches',return_value=4))
        mesh=DeviceMesh.from_group(dist.group.WORLD,'cpu')
        stage=Root().bfloat16();guards=[]
        cfg=SimpleNamespace(transformer_impl='transformer_engine',recompute_granularity='full')
        ddp=SimpleNamespace(reshard_after_forward=True,finalize=lambda:None)
        stack.enter_context(_torch_fsdp2_dense_schedule(forward_prefetch=False,accumulate_layers=0,
            accumulate_vision=False,retain_output_parameters_sync=True,guard_registry=guards))
        stack.enter_context(patch.object(native.DeviceMesh,'from_group',return_value=mesh))
        wrapper=native.TorchFullyShardedDataParallel(cfg,ddp,stage,process_group=dist.group.WORLD)
        guard,=guards
        optimizer_cfg=OptimizerConfig(optimizer='adam',lr=1e-5,bf16=True,params_dtype=torch.bfloat16,
                                       use_distributed_optimizer=False,clip_grad=0.)
        native_tensor=torch.tensor
        def cpu_tensor(*args,**kwargs):
            if kwargs.get('device')=='cuda':kwargs['device']='cpu'
            return native_tensor(*args,**kwargs)
        with patch.object(fused_adam,'te_device_type',return_value='cpu'),patch.object(torch,'tensor',side_effect=cpu_tensor):
            stack.enter_context(_torch_fsdp2_adam_storage(bf16_moments=False,master_remainders=True))
            raw=optimizer.Adam(wrapper.parameters(),lr=1e-5,betas=(.9,.95),eps=1e-8,weight_decay=.1,adam_w_mode=True)
            child=optimizer.Float16OptimizerWithFloat16Params(raw,optimizer_cfg,None,None)
            outer=ChainedOptimizer([child])
        calls=[]
        def fake_te_update(*_a,**_kw):calls.append('raw_step')
        raw.step=fake_te_update;outer.get_grad_norm=lambda:0.
        if mode=='skip':child.prepare_grads=lambda:True
        param,=guard.unit._get_fsdp_state()._fsdp_param_groups[0].fsdp_params
        if mode=='bad_owner':child.get_parameters=lambda:[]
        if mode=='duplicate_owner':child.get_parameters=lambda:[param.sharded_param,param.sharded_param]
        yield wrapper,outer,guard,calls


def check_mode(mode):
    import torch.distributed as dist
    from megatron.training import training
    from qwen_sft.megatron.head_residency_integration import guarded_training_entry
    with make_objects(mode) as (wrapper,outer,guard,calls):
        def fake_setup(*_a,**_kw):return [wrapper],outer,None
        def fake_train_step(*_a,**_kw):
            wrapper.zero_grad_buffer();outer.zero_grad()
            for _ in range(4):wrapper(torch.ones(1,dtype=torch.bfloat16)).backward()
            outer.step()
            return ({},False,False,False,0,None,None,0,None,4)
        with (patch.object(training,'setup_model_and_optimizer',fake_setup),
              patch.object(training,'train_step',fake_train_step),
              patch('megatron.core.num_microbatches_calculator.get_num_microbatches',return_value=4)):
            with guarded_training_entry([guard]):
                with patch.object(dist,'get_world_size',return_value=2 if mode=='bad_world' else 8):
                    if mode in ('bad_owner','duplicate_owner','bad_world'):
                        with pytest.raises(RuntimeError):training.setup_model_and_optimizer(None)
                        return
                    model,bound,_=training.setup_model_and_optimizer(None)
                assert model==[wrapper] and bound is outer
                if mode=='no_grad':
                    wrapper.zero_grad_buffer();outer.zero_grad()
                    with torch.no_grad(),pytest.raises(RuntimeError,match='eval/no_grad'):
                        wrapper(torch.ones(1,dtype=torch.bfloat16))
                    assert guard.failed and not calls
                elif mode=='save_grads':
                    with pytest.raises(RuntimeError,match='forbids checkpoint'):training.save_grads()
                    assert guard.failed and not calls
                elif mode=='skip':
                    with pytest.raises(RuntimeError,match='skipped'):training.train_step()
                    assert guard.failed and not calls
                else:
                    result=training.train_step();assert result[1:4]==(False,False,False)
                    assert calls==['raw_step']
                    with pytest.raises(RuntimeError,match='before zero_grad'):outer.step()
                    assert guard.failed
        with pytest.raises(RuntimeError):wrapper(torch.ones(1,dtype=torch.bfloat16))


@pytest.fixture(scope='module')
def gloo(tmp_path_factory):
    import torch.distributed as dist
    if not dist.is_gloo_available():pytest.skip('requires Gloo')
    path=tmp_path_factory.mktemp('pilot_setup')/'pg'
    dist.init_process_group('gloo',init_method=path.as_uri(),world_size=1,rank=0,timeout=timedelta(seconds=60))
    yield
    dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get('Q35_HEAD_PILOT_SETUP_CPU')!='1',reason='explicit pinned native setup-binding CPU contract')
@pytest.mark.parametrize('mode',['ok','bad_owner','duplicate_owner','bad_world','no_grad','save_grads','skip'])
def test_pinned_setup_binds_real_optimizer_objects_fail_closed(gloo,mode):
    pytest.importorskip('megatron.training.training')
    check_mode(mode)
