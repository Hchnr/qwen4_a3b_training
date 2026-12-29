"""Two-rank CPU test of the actual Megatron outer optimizer call topology.

The inner AdamW is a CPU proxy, not Transformer Engine FusedAdam.
"""
from contextlib import ExitStack
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh


def load_test_model():
    path=Path(__file__).with_name('test_qwen35_masked_head_residency.py')
    spec=importlib.util.spec_from_file_location('head_small_gate_model',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def rank_main(rank,root):
    import torch.distributed as dist
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from megatron.core.optimizer.optimizer import ChainedOptimizer, FP32Optimizer, MegatronOptimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule
    from qwen_sft.megatron.head_residency_integration import _OptimizerTransaction
    from qwen_sft.megatron.linear_ce import enable_masked_head
    helper=load_test_model()
    dist.init_process_group('gloo',init_method=(Path(root)/'pg').as_uri(),world_size=2,rank=rank,timeout=timedelta(seconds=120))
    try:
        mesh=DeviceMesh.from_group(dist.group.WORLD,'cpu')
        def run(candidate, inject=None):
            torch.manual_seed(425);stage=helper._Model().bfloat16();enable_masked_head([stage],chunk_rows=8)
            cfg=SimpleNamespace(transformer_impl='transformer_engine',recompute_granularity='full')
            ddp=SimpleNamespace(reshard_after_forward=True,finalize=lambda:None)
            with ExitStack() as stack:
                stack.enter_context(_torch_fsdp2_dense_schedule(forward_prefetch=False,accumulate_layers=0,
                    accumulate_vision=False,retain_output_parameters_sync=candidate,
                    skip_masked_head_backward_unshard=True,single_weight_all_gather=True,defer_output_prefetch=True))
                stack.enter_context(patch.object(native.DeviceMesh,'from_group',return_value=mesh))
                wrapper=native.TorchFullyShardedDataParallel(cfg,ddp,stage,process_group=dist.group.WORLD)
                head=stage.language_model.output_layer
                raw=torch.optim.AdamW(wrapper.parameters(),lr=.001,foreach=False)
                config=OptimizerConfig(optimizer='adam',lr=.001,clip_grad=0.,bf16=True,params_dtype=torch.bfloat16)
                # Native FP32Optimizer constructor creates an otherwise-unused CUDA
                # loss-scale scalar. Reproduce its state on CPU without initializing CUDA.
                child=FP32Optimizer.__new__(FP32Optimizer)
                MegatronOptimizer.__init__(child,raw,config,lambda *_:None)
                child._scale=torch.tensor([1.]);child.is_stub_optimizer=False
                outer=ChainedOptimizer([child])
                stack.enter_context(patch.object(outer,'get_grad_norm',return_value=0.0))
                tx=_OptimizerTransaction(stage._q35_parameter_only_residency_guard,wrapper,outer,child,raw) if candidate else None
                observations=[];counts={'ag':0,'rs':0}; native_ag,native_rs=dist.all_gather_into_tensor,dist.reduce_scatter_tensor
                def ag(output,*a,**kw):
                    if output.numel()==384:counts['ag']+=1
                    return native_ag(output,*a,**kw)
                def rs(output,*a,**kw):
                    x=kw.get('input',a[0] if a else None)
                    if x is not None and x.numel()==384:counts['rs']+=1
                    return native_rs(output,*a,**kw)
                stack.enter_context(patch.object(dist,'all_gather_into_tensor',new=ag))
                stack.enter_context(patch.object(dist,'reduce_scatter_tensor',new=rs))
                for step in range(3):
                    wrapper.zero_grad_buffer();outer.zero_grad()
                    for slot in range(4):
                        g=torch.Generator().manual_seed(4900+100*step+10*rank+slot)
                        x=torch.randn((13,1,8),generator=g,dtype=torch.bfloat16).requires_grad_()
                        labels=torch.randint(0,48,(1,13),generator=g)
                        mask=(torch.arange(13).reshape(1,13)%(2+rank)==slot%(2+rank)).float()
                        rows,loss=wrapper(x,labels,mask);(loss/40).backward()
                        group,=head._get_fsdp_state()._fsdp_param_groups
                        param,=group.fsdp_params
                        if inject=='zero_shard' and step==0 and slot==1:param.sharded_param.grad.to_local().zero_()
                        observations.append(param.sharded_param.grad.to_local().clone())
                        observations.extend((rows.detach().clone(),loss.detach().clone(),x.grad.clone()))
                        if inject=='early_zero' and step==0 and slot==0:
                            with pytest.raises(RuntimeError,match='zero_grad outside clean'):outer.zero_grad()
                            assert tx.guard.failed
                            return None,counts
                        if inject=='early_step' and step==0 and slot==0:
                            with pytest.raises(RuntimeError,match='before complete GA4'):outer.step()
                            assert tx.guard.failed
                            return None,counts
                        if inject=='child_zero' and step==0 and slot==0:
                            with pytest.raises(RuntimeError,match='model.zero_grad'):stage.language_model.decoder.layers[0].zero_grad()
                            assert tx.guard.failed
                            return None,counts
                        if inject=='raw_step' and step==0 and slot==0:
                            with pytest.raises(RuntimeError,match='TE optimizer step bypass'):raw.step()
                            assert tx.guard.failed
                            return None,counts
                    observations.extend(p.grad.to_local().clone() for p in wrapper.parameters() if p.grad is not None)
                    if inject=='skipped_step' and step==0:
                        child.prepare_grads=lambda:True
                        with pytest.raises(RuntimeError,match='skipped'):outer.step()
                        assert tx.guard.failed and not raw.state
                        return None,counts
                    success,_,_=outer.step();assert success is True
                    observations.extend(p.to_local().detach().clone() for p in wrapper.parameters())
                    for state in raw.state.values():
                        observations.extend(v.detach().clone() for v in state.values() if isinstance(v,torch.Tensor))
                if tx:tx.close()
                return observations,counts
        with patch('megatron.core.num_microbatches_calculator.get_num_microbatches',return_value=4):
            a,ac=run(False);b,bc=run(False);c,cc=run(True)
            corrupt,_=run(True,inject='zero_shard')
            run(True,inject='early_zero');run(True,inject='early_step')
            run(True,inject='child_zero');run(True,inject='raw_step');run(True,inject='skipped_step')
        assert ac==bc=={'ag':12,'rs':12} and cc=={'ag':3,'rs':12},(ac,bc,cc)
        assert len(a)==len(b)==len(c)==len(corrupt)
        assert all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
        assert all(torch.equal(x,y) for x,y in zip(a,c,strict=True))
        assert any(not torch.equal(x,y) for x,y in zip(a,corrupt,strict=True))
    finally:dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get('Q35_HEAD_NATIVE_OPTIMIZER_GLOO')!='1',reason='explicit 2-rank Gloo contract')
def test_actual_megatron_outer_optimizer_head_guard_gloo(tmp_path):
    pytest.importorskip('megatron.core.optimizer.optimizer')
    if not torch.distributed.is_gloo_available():pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(rank_main,args=(str(tmp_path),),nprocs=2)
