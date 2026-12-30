"""CPU-only pinned-runtime contract for the actual tiny bucketed Adam factory.

Synthetic parameters only. This does not exercise the real model or MFU.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist

from owner_mfsdp_tiny_optimizer import make_tiny_optimizer_factory
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW, make_cpu_fsdp_optimizer


class Parameter(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_contract_grad', None)

    @grad.setter
    def grad(self, value):
        self._contract_grad = value


class NativeStub:
    def __init__(self, optimizer, config, grad_scaler, init_state_fn, *, model_chunks):
        self.optimizer = optimizer


def main():
    if torch.cuda.is_initialized():
        raise RuntimeError('contract must not initialize CUDA')
    torch.set_num_threads(2)
    factory = make_tiny_optimizer_factory()
    if factory.func is not BucketedCPUShardAdamW or factory.keywords != {
            'bucket_bytes': 8 << 20, 'pageable_master': False, 'synchronize_preflight': True}:
        raise RuntimeError('tiny bucketed factory configuration differs')
    count = (8 << 20) // 8 + 1
    def parameters():
        return [Parameter(torch.full((count,), (i + 1) / 8, dtype=torch.bfloat16)) for i in range(2)]
    reference_params, actual_params = parameters(), parameters()
    options = {'lr': .001, 'weight_decay': 0., 'betas': (.9, .95), 'eps': 1e-8}
    temporary = torch.optim.AdamW(actual_params, **options)
    config = SimpleNamespace(optimizer='adam', decoupled_weight_decay=True, optimizer_cpu_offload=False,
        use_precision_aware_optimizer=True, main_params_rounding='nearest', clip_grad=1.,
        dsa_indexer_clip_grad=None, lr=.001, weight_decay=0., adam_beta1=.9, adam_beta2=.95, adam_eps=1e-8)
    wrapper = make_cpu_fsdp_optimizer(NativeStub, owner_key='cpu_adamw_owners',
        load_owner_key='cpu_adamw_owners', optimizer_factory=factory, enforce_global_finite=True)
    actual = wrapper(temporary, config, None, None, model_chunks=[object()]).optimizer
    reference = CPUShardAdamW(reference_params, **options)
    if not isinstance(actual, BucketedCPUShardAdamW):
        raise RuntimeError('wrapper did not construct the bucketed implementation')
    with tempfile.TemporaryDirectory(prefix='owner-tiny-cpu-gloo-', dir='/tmp') as directory:
        dist.init_process_group('gloo', init_method=Path(directory, 'store').as_uri(), rank=0, world_size=1)
        try:
            actual.initialize()
            if any(set(actual.state[p]) != {'master_param', 'step', 'exp_avg', 'exp_avg_sq'} for p in actual_params):
                raise RuntimeError('optimizer state initialization differs')
            calls = [0]
            original_step = actual._cpu_optimizer.step
            def count_step(*args, **kwargs):
                calls[0] += 1
                return original_step(*args, **kwargs)
            actual._cpu_optimizer.step = count_step
            for step in (1, 2):
                for i, (a, b) in enumerate(zip(actual_params, reference_params, strict=True)):
                    gradient = torch.full((count,), (i + step + 1) / 100, dtype=torch.float32)
                    a.grad = gradient.clone(); b.grad = gradient.clone()
                reference.step(); actual.step(); actual.confirm_global_commit()
                for a, b in zip(actual_params, reference_params, strict=True):
                    if not torch.equal(a, b):
                        raise RuntimeError('bucketed/reference parameter mismatch')
                    for key in ('master_param', 'step', 'exp_avg', 'exp_avg_sq'):
                        if not torch.equal(actual.state[a][key], reference.state[b][key]):
                            raise RuntimeError('bucketed/reference Adam state mismatch: ' + key)
            if calls[0] != 4 or actual.peak_staging_bytes != 8 << 20:
                raise RuntimeError('did not exercise two distinct buckets per step')
            if torch.cuda.is_initialized():
                raise RuntimeError('CPU-only contract initialized CUDA')
        finally:
            dist.destroy_process_group()
    print(json.dumps({'status': 'PASS', 'world': 1, 'steps': 2, 'buckets_per_step': 2,
                      'bucket_bytes': actual.bucket_bytes, 'cuda_initialized': False,
                      'scope': 'synthetic CPU optimizer factory; not model equivalence or MFU'}), flush=True)


if __name__ == '__main__':
    main()
