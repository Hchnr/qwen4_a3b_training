"""Real WORLD2 CPU contract for default-off mode and mismatch rejection."""
import os
from pathlib import Path
import subprocess
import sys


def test_overlap_world_mode_preflight():
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    source=str(Path(__file__).resolve().parents[2]/'src')
    env['PYTHONPATH']=source+os.pathsep+env.get('PYTHONPATH','')
    for name in ('RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK',
                 'MASTER_ADDR','MASTER_PORT','PET_NNODES','PET_NODE_RANK','PET_WORLD_SIZE',
                 'PET_MASTER_PORT','PET_MASTER_ADDR','PET_NPROC_PER_NODE'):
        env.pop(name,None)
    subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',
                    str(Path(__file__).resolve())],env=env,check=True,timeout=90)


def _main():
    import torch
    import torch.distributed as dist
    from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW

    class Parameter(torch.nn.Parameter):
        @property
        def grad(self):return getattr(self,'_test_grad',None)
        @grad.setter
        def grad(self,value):self._test_grad=value

    dist.init_process_group('gloo')
    try:
        rank=dist.get_rank()
        def make(overlap):
            p=Parameter(torch.ones(8,dtype=torch.bfloat16));p.grad=torch.ones(8)
            opt=BucketedCPUShardAdamW([p],lr=.01,weight_decay=.1,betas=(.9,.95),eps=1e-8,
                                     bucket_bytes=32,synchronize_preflight=True,overlap_transfers=overlap)
            return p,opt
        p,opt=make(bool(rank))
        try:opt.step()
        except RuntimeError as exc:
            if 'overlap mode differs across WORLD' not in str(exc):raise
        else:raise AssertionError('mismatched overlap modes accepted')
        if opt.state or opt._cpu_optimizer is not None:raise AssertionError('allocation occurred before failed mode vote')
        p,opt=make(False);opt.step()
        if not opt.pending_global_commit:raise AssertionError('missing pending commit')
        opt.confirm_global_commit()
        if opt.poisoned or opt.pending_global_commit:raise AssertionError('default-off WORLD commit failed')
    finally:dist.destroy_process_group()


if __name__=='__main__':_main()
