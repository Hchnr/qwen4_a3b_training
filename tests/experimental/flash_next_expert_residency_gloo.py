"""CPU WORLD2 fault propagation for the private-MFSDP residency harness."""
import importlib.util
import os
from pathlib import Path

import torch.distributed as dist

from qwen_sft.megatron.flash_next.expert_residency import (
    agree_diagnostic_residency, install_expert_residency,
)

spec=importlib.util.spec_from_file_location('fake_residency_test',Path(__file__).resolve().parents[1]/'unit/test_flash_next_expert_residency.py')
test=importlib.util.module_from_spec(spec);spec.loader.exec_module(test)
dist.init_process_group('gloo')
rank=dist.get_rank();world=dist.get_world_size()
assert world==2
try:
    env={'QWEN_FLASH_EXPERT_RESIDENCY':'hold:0' if rank==0 else 'observe:0'}
    try:agree_diagnostic_residency(env,rank=rank,world_size=world)
    except RuntimeError as exc:assert 'mode differs' in str(exc)
    else:raise AssertionError('mixed mode accepted')
    m=test.FakeModule();c=test.FakeContext(m);o=test.FakeOptimizer(m)
    def inspect(*args,**kwargs):
        if rank==1:raise ValueError('injected peer failure')
        return m,c,{'name':'unit','elements':1,'groups':[]}
    try:install_expert_residency(m,o,mode='hold',layer=0,rank=rank,world_size=world,out='/tmp',inspect=inspect)
    except RuntimeError as exc:assert 'WORLD preflight failed' in str(exc)
    else:raise AssertionError('rank-local failure accepted')
    assert 'reshard' not in vars(m) and 'finish_grad_sync' not in vars(c) and 'step' not in vars(o)
    def inspect_ok(*args,**kwargs):return m,c,{'name':'unit','elements':1,'groups':[]}
    if rank==1:
        def fail(*args,**kwargs):raise RuntimeError('injected hook failure')
        m.register_forward_pre_hook=fail
    try:install_expert_residency(m,o,mode='hold',layer=0,rank=rank,world_size=world,out='/tmp',inspect=inspect_ok)
    except RuntimeError as exc:assert 'WORLD install failed' in str(exc)
    else:raise AssertionError('partial install accepted')
    assert 'reshard' not in vars(m) and 'finish_grad_sync' not in vars(c) and 'step' not in vars(o)
    assert '_allgather_model_weight' not in vars(m._parameter_groups[0])
    dist.barrier()
    print(f'RANK {rank} OK',flush=True)
finally:dist.destroy_process_group()
