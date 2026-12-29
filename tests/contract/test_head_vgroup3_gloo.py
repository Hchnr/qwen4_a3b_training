"""Two-rank structural GA4 interaction test; three-layer Torch checkpoint proxy.

This is not the 27-layer Megatron/TE vision graph, a GPU gate, or numerical proof
for the real multimodal model.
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
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.utils.checkpoint import checkpoint


def helper_module():
    spec=importlib.util.spec_from_file_location('small_head_helper',Path(__file__).with_name('test_qwen35_masked_head_residency.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class VisionDecoder(nn.Module):
    def __init__(self):
        super().__init__();self.layers=nn.Sequential(nn.Linear(8,8),nn.Linear(8,8),nn.Linear(8,8));self.counts=[0,0]
    def block(self,x):
        self.counts[int(torch.is_grad_enabled())]+=1
        return self.layers(x)
    def forward(self,x):return checkpoint(self.block,x,use_reentrant=True,preserve_rng_state=True)


def rank_main(rank,root):
    import torch.distributed as dist
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from megatron.core.optimizer.optimizer import ChainedOptimizer,FP32Optimizer,MegatronOptimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule
    from qwen_sft.megatron.head_residency_integration import _OptimizerTransaction
    from qwen_sft.megatron.linear_ce import enable_masked_head
    helper=helper_module()
    class Model(helper._Model):
        def __init__(self):
            super().__init__();self.vision_model=nn.Module();self.vision_model.decoder=VisionDecoder()
        def forward(self,hidden,labels,mask):
            return super().forward(self.vision_model.decoder(hidden),labels,mask)
    dist.init_process_group('gloo',init_method=(Path(root)/'pg').as_uri(),world_size=2,rank=rank,timeout=timedelta(seconds=120))
    try:
        mesh=DeviceMesh.from_group(dist.group.WORLD,'cpu')
        def run(candidate,corrupt=False):
            torch.manual_seed(425);stage=Model().bfloat16();enable_masked_head([stage],chunk_rows=8)
            cfg=SimpleNamespace(transformer_impl='transformer_engine',recompute_granularity='full')
            ddp=SimpleNamespace(reshard_after_forward=True,finalize=lambda:None)
            with ExitStack() as stack:
                stack.enter_context(_torch_fsdp2_dense_schedule(forward_prefetch=False,accumulate_layers=0,
                    accumulate_vision=True,vision_stack=True,retain_output_parameters_sync=candidate,
                    skip_masked_head_backward_unshard=True,single_weight_all_gather=True,defer_output_prefetch=True))
                stack.enter_context(patch.object(native.DeviceMesh,'from_group',return_value=mesh))
                wrapper=native.TorchFullyShardedDataParallel(cfg,ddp,stage,process_group=dist.group.WORLD)
                head=stage.language_model.output_layer;vision=stage.vision_model.decoder
                raw=torch.optim.AdamW(wrapper.parameters(),lr=.001,foreach=False)
                optcfg=OptimizerConfig(optimizer='adam',lr=.001,clip_grad=0.,bf16=True,params_dtype=torch.bfloat16)
                child=FP32Optimizer.__new__(FP32Optimizer);MegatronOptimizer.__init__(child,raw,optcfg,lambda *_:None)
                child._scale=torch.tensor([1.]);child.is_stub_optimizer=False
                outer=ChainedOptimizer([child]);stack.enter_context(patch.object(outer,'get_grad_norm',return_value=0.0))
                tx=_OptimizerTransaction(stage._q35_parameter_only_residency_guard,wrapper,outer,child,raw) if candidate else None
                observations=[];counts={'ag':0,'rs':0};native_ag,native_rs=dist.all_gather_into_tensor,dist.reduce_scatter_tensor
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
                        labels=torch.randint(0,48,(1,13),generator=g);mask=(torch.arange(13).reshape(1,13)%(2+rank)==slot%(2+rank)).float()
                        rows,loss=wrapper(x,labels,mask);(loss/40).backward()
                        head_group,=head._get_fsdp_state()._fsdp_param_groups
                        vision_group,=vision._get_fsdp_state()._fsdp_param_groups
                        hp,=head_group.fsdp_params
                        assert head_group.reduce_grads and head_group.is_unsharded==(candidate and slot<3)
                        assert vision_group.reduce_grads==(slot==3) and vision_group.is_unsharded==(slot<3)
                        if corrupt and step==0 and slot==1:hp.sharded_param.grad.to_local().zero_()
                        observations.extend((hp.sharded_param.grad.to_local().clone(),rows.detach().clone(),loss.detach().clone(),x.grad.clone()))
                    observations.extend(p.grad.to_local().clone() for p in wrapper.parameters() if p.grad is not None)
                    success,_,_=outer.step();assert success is True
                    observations.extend(p.to_local().detach().clone() for p in wrapper.parameters())
                    for state in raw.state.values():observations.extend(v.detach().clone() for v in state.values() if isinstance(v,torch.Tensor))
                assert vision.counts==[12,12],vision.counts
                if tx:tx.close()
                return observations,counts
        with patch('megatron.core.num_microbatches_calculator.get_num_microbatches',return_value=4):
            a,ac=run(False);b,bc=run(False);c,cc=run(True);bad,_=run(True,corrupt=True)
        assert ac==bc=={'ag':12,'rs':12} and cc=={'ag':3,'rs':12},(ac,bc,cc)
        assert len(a)==len(b)==len(c)==len(bad)
        assert all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
        assert all(torch.equal(x,y) for x,y in zip(a,c,strict=True))
        assert any(not torch.equal(x,y) for x,y in zip(a,bad,strict=True))
    finally:dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get('Q35_HEAD_VGROUP3_GLOO')!='1',reason='explicit structural 2-rank Gloo test')
def test_vision_checkpoint_and_head_residency_ga4(tmp_path):
    pytest.importorskip('megatron.core.optimizer.optimizer')
    if not torch.distributed.is_gloo_available():pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(rank_main,args=(str(tmp_path),),nprocs=2)
