"""WORLD gate tests around the real Megatron one-child ChainedOptimizer."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_distributed_bucket_guard_and_failure_propagation():
    pytest.importorskip('megatron.core')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for name in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK', 'ROLE_RANK',
                 'MASTER_ADDR', 'MASTER_PORT', 'PET_NNODES', 'PET_NODE_RANK', 'PET_WORLD_SIZE',
                 'PET_MASTER_PORT', 'PET_MASTER_ADDR', 'PET_NPROC_PER_NODE'):
        env.pop(name, None)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve())], env=env, check=True, timeout=90)


def _run():
    from functools import partial
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    import megatron.core.optimizer.optimizer as megatron_optimizer
    from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
    from qwen_sft.megatron.fsdp_optimizer import make_cpu_fsdp_optimizer

    class Parameter(torch.nn.Parameter):
        @property
        def grad(self):
            return getattr(self, '_fsdp_grad', None)
        @grad.setter
        def grad(self, value):
            self._fsdp_grad = value

    class Native:
        def __init__(self, optimizer, config, grad_scaler, init_state_fn, *, model_chunks):
            self.optimizer, self.config, self.model_chunks = optimizer, config, model_chunks
            self.is_stub_optimizer = False
        @property
        def param_groups(self):
            return self.optimizer.param_groups
        def get_parameters(self):
            return [p for group in self.optimizer.param_groups for p in group['params']]
        def prepare_grads(self):
            return False
        def get_grad_stats_parallel_group(self):
            return dist.group.WORLD
        def get_grad_norm(self):
            total = sum((p.grad.square().sum() for p in self.get_parameters() if p.grad is not None), torch.tensor(0.))
            dist.all_reduce(total)
            return total.sqrt()
        def step_with_ready_grads(self):
            self.optimizer.step()
            assert self.optimizer.pending_global_commit
            try:
                self.optimizer.state_dict()
                raise AssertionError('pending WORLD update was checkpointable')
            except RuntimeError as exc:
                assert 'cannot be checkpointed' in str(exc)
            return True

    config = SimpleNamespace(optimizer='adam', decoupled_weight_decay=True, optimizer_cpu_offload=False,
                             use_precision_aware_optimizer=True, main_params_rounding='nearest',
                             clip_grad=.1, dsa_indexer_clip_grad=None, grad_norm_skip_threshold=float('inf'),
                             use_precision_aware_optimizer_no_fp8_or_ds_fp8=False,
                             reuse_grad_buf_for_mxfp8_param_ag=False,
                             overlap_param_gather_with_optimizer_step=False, log_num_zeros_in_grad=False,
                             lr=.01, weight_decay=.1, adam_beta1=.9, adam_beta2=.95, adam_eps=1e-8)
    adapter = make_cpu_fsdp_optimizer(Native, owner_key='owner', load_owner_key='owner',
                                      optimizer_factory=partial(BucketedCPUShardAdamW, bucket_bytes=16,
                                                                synchronize_preflight=True),
                                      enforce_global_finite=True)
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    try:
        def make():
            parameters = [Parameter(torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16)),
                          Parameter(torch.tensor([2., 3., 4., 5.], dtype=torch.bfloat16))]
            native = torch.optim.SGD([{'params': parameters, 'weight_decay': .1}], lr=.01)
            wrapped = adapter(native, config, None, None, model_chunks=[object()])
            chain = ChainedOptimizer([wrapped])
            chain._compute_grad_norms_by_group = lambda: {}
            return parameters, wrapped, chain

        def clip(parameters, max_norm, total_norm, use_decoupled_grad=False):
            factor = min(1., max_norm / (float(total_norm) + 1e-6))
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(factor)
        megatron_optimizer.clip_grad_by_total_norm_fp32 = clip

        for invalid in (float('nan'), float('inf'), 0.):
            bad_config = SimpleNamespace(**vars(config))
            bad_config.clip_grad = invalid
            p = Parameter(torch.ones(4, dtype=torch.bfloat16))
            native = torch.optim.SGD([p], lr=.01)
            try:
                adapter(native, bad_config, None, None, model_chunks=[object()])
                raise AssertionError('invalid clip was accepted')
            except ValueError as exc:
                assert 'positive global clipping' in str(exc)

        # One finite and globally clipped update, including zero-grad decay.
        params, wrapped, chain = make()
        params[0].grad = torch.ones(4) * (rank + 1)
        params[1].grad = torch.zeros(4)
        success, norm, _ = chain.step()
        assert success and float(norm) > .1
        assert all(wrapped.optimizer.state[p]['step'].item() == 1 for p in params)
        assert not wrapped.optimizer.pending_global_commit
        assert wrapped.optimizer.state[params[1]]['master_param'][0] < 2.

        # Native finite grad-norm skip must not create state or change weights.
        skip_params, skip, skip_chain = make()
        skip_before = [p.clone() for p in skip_params]
        for p in skip_params:
            p.grad = torch.ones(4)
        config.grad_norm_skip_threshold = .01
        success, _, _ = skip_chain.step()
        assert not success and not skip.optimizer.state
        assert all(torch.equal(p, b) for p, b in zip(skip_params, skip_before, strict=True))
        config.grad_norm_skip_threshold = float('inf')

        # One-rank non-finite value aborts before any update on either rank.
        bad_params, bad, bad_chain = make()
        before = [p.clone() for p in bad_params]
        for p in bad_params:
            p.grad = torch.ones(4)
        if rank == 1:
            bad_params[0].grad[0] = float('inf')
        try:
            bad_chain.step()
            raise AssertionError('non-finite norm was accepted')
        except RuntimeError as exc:
            assert 'non-finite global gradient norm' in str(exc)
        assert all(torch.equal(p, b) for p, b in zip(bad_params, before, strict=True))
        assert not bad.optimizer.state

        # A misconfigured norm group on one rank fails before norm reduction.
        group_params, group_wrapper, group_chain = make()
        for p in group_params:
            p.grad = torch.ones(4)
        if rank == 1:
            group_wrapper.get_grad_stats_parallel_group = lambda: object()
        try:
            group_chain.step()
            raise AssertionError('non-WORLD norm group was accepted')
        except RuntimeError as exc:
            assert 'gradient norm group failed across WORLD' in str(exc)
        assert not group_wrapper.optimizer.state

        # A missing finite-norm token on one rank fails on both before mutation.
        token_params, token_wrapper, token_chain = make()
        for p in token_params:
            p.grad = torch.ones(4)
        token_wrapper.prepare_grads()
        token_chain.get_grad_norm()
        if rank == 1:
            token_wrapper._finite_norm_verified = False
        try:
            token_wrapper.step_with_ready_grads()
            raise AssertionError('missing norm token was accepted')
        except RuntimeError as exc:
            assert 'finite WORLD norm on every rank' in str(exc)
        assert token_wrapper.optimizer.poisoned and not token_wrapper.optimizer.state

        # A one-rank local preflight error prevents both ranks allocating state.
        pre_params, pre, pre_chain = make()
        for p in pre_params:
            p.grad = torch.ones(4)
        if rank == 1:
            pre.optimizer.bucket_bytes = 8
        try:
            pre_chain.step()
            raise AssertionError('oversized shard was accepted')
        except RuntimeError as exc:
            assert 'preflight failed across WORLD' in str(exc)
        assert not pre.optimizer.state

        # A one-rank allocation failure is voted on before any bucket update.
        alloc_params, alloc, alloc_chain = make()
        original = [p.clone() for p in alloc_params]
        for p in alloc_params:
            p.grad = torch.ones(4)
        if rank == 1:
            def fail_initialize(*_args, **_kwargs):
                raise RuntimeError('injected allocation failure')
            alloc.optimizer.initialize = fail_initialize
        try:
            alloc_chain.step()
            raise AssertionError('allocation failure was accepted')
        except RuntimeError as exc:
            assert 'allocation failed across WORLD' in str(exc)
        assert alloc.optimizer.poisoned
        assert all(torch.equal(p, b) for p, b in zip(alloc_params, original, strict=True))

        # A failure after one local bucket poisons every rank, before commit.
        fail_params, fail, fail_chain = make()
        for p in fail_params:
            p.grad = torch.ones(4)
        fail.optimizer.initialize()
        original_step = fail.optimizer._cpu_optimizer.step
        calls = []
        def injected():
            calls.append(1)
            if rank == 0 and len(calls) == 2:
                raise RuntimeError('injected failure after first bucket')
            return original_step()
        fail.optimizer._cpu_optimizer.step = injected
        try:
            fail_chain.step()
            raise AssertionError('partial update was accepted')
        except RuntimeError as exc:
            assert 'update failed across WORLD' in str(exc)
        assert fail.optimizer.poisoned
        try:
            fail.optimizer.state_dict()
            raise AssertionError('poisoned checkpoint was accepted')
        except RuntimeError as exc:
            assert 'cannot be checkpointed' in str(exc)
        print(f'RANK {rank} CHAIN_GLOBAL_CLIP_FINITE_PREFLIGHT_PARTIAL_FAILURE PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    _run()
