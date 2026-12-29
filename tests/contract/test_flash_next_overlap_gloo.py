"""Gloo failure/commit contract with mocked CUDA; not a GPU test."""
import os
from pathlib import Path
import subprocess
import sys


def test_overlap_world_preflight_and_poison():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for name in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK', 'ROLE_RANK',
                 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(name, None)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve())], env=env, check=True, timeout=90)


def _run():
    from functools import partial
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    import qwen_sft.megatron.flash_next.cpu_adamw_overlap as overlap
    from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
    from qwen_sft.megatron.fsdp_optimizer import make_cpu_fsdp_optimizer

    class Parameter(torch.nn.Parameter):
        @property
        def grad(self):
            return getattr(self, '_fsdp_grad', None)

        @grad.setter
        def grad(self, value):
            self._fsdp_grad = value

    class Runtime:
        fail = False

        def __init__(self, device):
            self.count = 0

        def copy_to_cpu(self, bucket, staging):
            self.count += 1
            if self.fail and dist.get_rank() == 0 and self.count == 2:
                raise RuntimeError('injected post-update stream failure')
            offset = 0
            for shard in bucket.shards:
                n = shard.grad.numel()
                staging[offset:offset+n].view_as(shard.grad).copy_(shard.grad)
                offset += n
            return self.count

        def wait_copy_to_cpu(self, event):
            pass

        def copy_to_device(self, bucket):
            for shard in bucket.shards:
                shard.weight.copy_(shard.master)

        def finish(self):
            pass

    class Native:
        def __init__(self, optimizer, config, grad_scaler, init_state_fn, *, model_chunks):
            self.optimizer = optimizer

        def step_with_ready_grads(self):
            self.optimizer.step()
            return True

    config = SimpleNamespace(optimizer='adam', decoupled_weight_decay=True, optimizer_cpu_offload=False,
                             use_precision_aware_optimizer=True, main_params_rounding='nearest',
                             clip_grad=.1, dsa_indexer_clip_grad=None,
                             lr=.01, weight_decay=.1, adam_beta1=.9, adam_beta2=.95, adam_eps=1e-8)
    wrapped_class = make_cpu_fsdp_optimizer(
        Native, owner_key='owner', load_owner_key='owner', enforce_global_finite=True,
        optimizer_factory=partial(BucketedCPUShardAdamW, bucket_bytes=16,
                                  synchronize_preflight=True, overlap_transfers=True))
    original_empty_like = torch.empty_like

    def fake_empty_like(*args, **kwargs):
        if kwargs.get('pin_memory'):
            kwargs['pin_memory'] = False
        return original_empty_like(*args, **kwargs)

    torch.empty_like = fake_empty_like
    torch.cuda.synchronize = lambda device: None
    overlap._CudaRuntime = Runtime
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    try:
        def make():
            params = [Parameter(torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16)),
                      Parameter(torch.tensor([2., 3., 4., 5.], dtype=torch.bfloat16))]
            for param in params:
                param.grad = torch.ones(4)
            initial = torch.optim.SGD(params, lr=.01)
            wrapper = wrapped_class(initial, config, None, None, model_chunks=[object()])
            wrapper._finite_norm_verified = True
            return params, wrapper

        # All ranks reject the second-stage preflight if one rank fails it.
        def invalid_on_one_rank(*args):
            if rank == 1:
                raise RuntimeError('injected buffer validation failure')
            return torch.device('cpu')

        overlap._validate = invalid_on_one_rank
        params, wrapper = make()
        before = [p.clone() for p in params]
        try:
            wrapper.step_with_ready_grads()
            raise AssertionError('invalid allocation was accepted')
        except RuntimeError as exc:
            assert 'allocation failed across WORLD' in str(exc)
        assert wrapper.optimizer.poisoned
        assert all(torch.equal(p, old) for p, old in zip(params, before, strict=True))
        assert all(wrapper.optimizer.state[p]['step'].item() == 0 for p in params)

        # Successful updates become checkpointable only after WORLD commit.
        overlap._validate = lambda *args: torch.device('cpu')
        params, wrapper = make()
        assert wrapper.step_with_ready_grads()
        assert not wrapper.optimizer.poisoned and not wrapper.optimizer.pending_global_commit
        assert all(wrapper.optimizer.state[p]['step'].item() == 1 for p in params)

        # A failed local stream after partial work poisons every rank.
        params, wrapper = make()
        Runtime.fail = True
        try:
            wrapper.step_with_ready_grads()
            raise AssertionError('failed update was committed')
        except RuntimeError as exc:
            assert 'update failed across WORLD' in str(exc)
        assert wrapper.optimizer.poisoned
        try:
            wrapper.optimizer.state_dict()
            raise AssertionError('poisoned optimizer was checkpointable')
        except RuntimeError as exc:
            assert 'cannot be checkpointed' in str(exc)
        print(f'rank={rank} overlap Gloo preflight/commit/failure PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    _run()
