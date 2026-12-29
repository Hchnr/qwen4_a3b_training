"""Construct the pinned real Megatron/TE optimizer chain without executing CUDA kernels."""
import os
from unittest.mock import patch
import pytest
import torch
from torch import nn


@pytest.mark.skipif(os.environ.get('Q35_HEAD_NATIVE_TE_CPU')!='1',reason='explicit pinned Megatron/TE CPU constructor contract')
def test_pinned_native_te_remainders_chain_can_be_constructed_on_cpu():
    from megatron.core import optimizer
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.optimizer.optimizer import ChainedOptimizer,FP32Optimizer
    from transformer_engine.pytorch.optimizers import FusedAdam,fused_adam
    from qwen_sft.megatron.fsdp import _torch_fsdp2_adam_storage
    p=nn.Parameter(torch.ones(8,dtype=torch.bfloat16))
    cfg=OptimizerConfig(optimizer='adam',lr=1e-5,bf16=True,params_dtype=torch.bfloat16,use_distributed_optimizer=False)
    native_tensor=torch.tensor
    def cpu_tensor(*args,**kwargs):
        if kwargs.get('device')=='cuda':kwargs['device']='cpu'
        return native_tensor(*args,**kwargs)
    with patch.object(fused_adam,'te_device_type',return_value='cpu'), patch.object(torch,'tensor',side_effect=cpu_tensor):
        with _torch_fsdp2_adam_storage(bf16_moments=False,master_remainders=True):
            raw=optimizer.Adam([p],lr=1e-5,betas=(.9,.95),eps=1e-8,weight_decay=.1,adam_w_mode=True)
            child=optimizer.Float16OptimizerWithFloat16Params(raw,cfg,None,None)
            outer=ChainedOptimizer([child])
            assert isinstance(raw,FusedAdam) and isinstance(child,FP32Optimizer)
            assert type(outer) is ChainedOptimizer and outer.chained_optimizers==[child]
            assert raw.master_weights and raw.store_param_remainders and raw.use_decoupled_grad
            raw.initialize_state(p)
            assert raw.state[p]['master_param'].dtype==torch.int16
            assert raw.state[p]['exp_avg'].dtype==raw.state[p]['exp_avg_sq'].dtype==torch.float32
