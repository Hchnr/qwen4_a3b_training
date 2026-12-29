"""Run pinned native chain with CPU child doubles under two-rank Gloo."""
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_pinned_chain_world_finite_guard():
    pytest.importorskip('megatron.core.optimizer.optimizer')
    subprocess.run(
        [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
         str(Path(__file__).resolve())],
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'},
        check=True, timeout=120,
    )


def _run():
    import math
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from megatron.core.optimizer import optimizer as native_optimizer
    from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedChainedOptimizer, FullyShardedOptimizer
    from qwen_sft.megatron.experimental.chain_guard import make_guarded_chain_type
    from qwen_sft.megatron.experimental.single_guard import make_guarded_single_type

    def cpu_grad_norm(grads, norm_type=2, grad_stats_parallel_group=None):
        total = torch.tensor(sum(float(x.square().sum()) for x in grads), dtype=torch.float64)
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=grad_stats_parallel_group)
        return total.sqrt().item()

    native_optimizer.get_grad_norm_fp32 = cpu_grad_norm  # native norm requires CUDA
    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        secondary = dist.new_group(ranks=[0, 1])
        config = SimpleNamespace(clip_grad=1.0, dsa_indexer_clip_grad=None,
            overlap_param_gather_with_optimizer_step=False, reuse_grad_buf_for_mxfp8_param_ag=False,
            log_num_zeros_in_grad=False, grad_norm_skip_threshold=math.inf)

        class Child:
            def __init__(self, index, group, shared, main, mtp, found, fail):
                self.index = index
                self.chain_guard_identity = f'child-{index}'
                self.chain_guard_cpu_mock = True
                self.group = group
                self.config = config
                self.model_chunks = []
                self.is_stub_optimizer = False
                self.param_groups = [{'params': []}]
                self.requires_individual_grad_stats = not shared
                self.main, self.mtp = torch.tensor([main]), torch.tensor([mtp])
                self.found, self.fail = found, fail
                self.weight = torch.tensor(float(index))
                self.optimizer = SimpleNamespace(poisoned=False)
                self._finite_norm_verified = False
                self.updates = 0
            def prepare_grads(self):
                self._finite_norm_verified = False
                return self.found
            def get_grad_stats_parallel_group(self): return self.group
            def get_grads_for_grad_norm(self, group=None): return [self.main if group is None else self.mtp]
            def get_grad_norm(self): return cpu_grad_norm([self.main], grad_stats_parallel_group=self.group)
            def has_grad_norm_group(self, group): return group == 'mtp'
            def get_parameters(self): return []
            def step_with_ready_grads(self):
                assert self._finite_norm_verified
                if self.fail: raise RuntimeError('injected child failure')
                self.weight.add_(1)
                self.updates += 1
                return True

        GuardedChain = make_guarded_chain_type(FullyShardedChainedOptimizer, allow_mock_multichild=True)
        for shared in (True, False):
            for mode in ('ok', 'main_nan', 'main_inf', 'mtp_nan', 'mtp_inf', 'found', 'child_fail'):
                bad = mode.split('_')[-1]
                bad_value = float(bad) if bad in ('nan', 'inf') and rank == 1 else 1.0
                children = [Child(i, dist.group.WORLD if shared or i == 0 else secondary, shared,
                    bad_value if mode.startswith('main_') and i == 1 else 1.0,
                    bad_value if mode.startswith('mtp_') and i == 1 else 1.0,
                    mode == 'found' and rank == 1 and i == 1,
                    mode == 'child_fail' and rank == 0 and i == 0) for i in range(2)]
                chain = GuardedChain(children)
                try:
                    success, _, _ = chain.step()
                    if mode == 'ok':
                        assert success and [c.updates for c in children] == [1, 1]
                    elif mode == 'found':
                        assert not success and [c.updates for c in children] == [0, 0]
                    else:
                        raise AssertionError(f'{mode} should fail')
                except RuntimeError:
                    assert mode not in ('ok', 'found')
                    assert chain._chain_poisoned
                    if mode != 'child_fail':
                        assert [c.updates for c in children] == [0, 0]
                    else:
                        assert children[1].updates == 0
                        assert children[0].updates == (1 if rank == 1 else 0)
                    assert all(c.optimizer.poisoned for c in children)
                    for action in (lambda: chain.step(), lambda: chain.state_dict(),
                                   lambda: chain.sharded_state_dict({})):
                        try: action()
                        except RuntimeError: pass
                        else: raise AssertionError('poisoned chain allowed reuse/checkpoint')
                assert not any(c._finite_norm_verified for c in children)
        disabled_children = [Child(i, dist.group.WORLD, True, 1.0, 1.0, False, False)
                             for i in range(2)]
        disabled = make_guarded_chain_type(FullyShardedChainedOptimizer)(disabled_children)
        try: disabled.step()
        except RuntimeError: pass
        else: raise AssertionError('multi-child path should be disabled')
        assert disabled._chain_poisoned and not any(c.updates for c in disabled_children)
        for method in ('prepare_grads', 'get_grad_norm', '_compute_grad_norms_by_group',
                       'step_with_ready_grads'):
            child = Child(0, dist.group.WORLD, True, 1.0, 1.0, False, False)
            chain = make_guarded_chain_type(FullyShardedChainedOptimizer)([child])
            try: getattr(chain, method)()
            except RuntimeError: pass
            else: raise AssertionError(f'out of order chain {method} accepted')
            assert chain._chain_poisoned and not child.updates
        child = Child(0, dist.group.WORLD, True, 1.0, 1.0, False, False)
        active_chain = make_guarded_chain_type(FullyShardedChainedOptimizer)([child])
        active_chain._guard_phase = 'groups'
        for action in (lambda: active_chain.state_dict(), lambda: active_chain.sharded_state_dict({}),
                       lambda: active_chain.load_state_dict({})):
            try: action()
            except RuntimeError: pass
            else: raise AssertionError('active chain allowed checkpoint access')

        config.timers = None
        config.use_precision_aware_optimizer_no_fp8_or_ds_fp8 = False
        config.use_precision_aware_optimizer = False
        def cpu_clip(params, max_norm, total_norm, use_decoupled_grad=False):
            factor = min(1.0, max_norm / (float(total_norm) + 1e-6))
            for p in params: p.grad.mul_(factor)
        native_optimizer.clip_grad_by_total_norm_fp32 = cpu_clip

        class FakeSingle(FullyShardedOptimizer):
            # Retain the pinned FSDP class and native MixedPrecisionOptimizer.step;
            # replace GPU-only storage/norm with explicit CPU test doubles.
            def __init__(self, main, mtp, found=False, fail=False, main_excludes_mtp=False, mismatch=False):
                self.config = config
                self.chain_guard_identity = 'single-fsdp'
                # The CPU double intentionally uses Gloo all-reduces. This flag
                # does not establish the ordering of real FSDP child collectives.
                self.single_guard_inner_collectives_audited = True
                self.optimizer = SimpleNamespace(poisoned=False, param_groups=[])
                self.main = torch.nn.Parameter(torch.tensor([0.0]))
                self.main.grad = torch.tensor([main])
                self.mtp = torch.nn.Parameter(torch.tensor([0.0]))
                self.mtp.grad = torch.tensor([mtp])
                self.mtp.grad_norm_group = 'mtp'
                self.found, self.fail = found, fail
                self.main_excludes_mtp = main_excludes_mtp
                self.mismatch = mismatch
                self.updates = 0
            def prepare_grads(self): return self.found
            def get_parameters(self): return [self.main, self.mtp]
            def get_grad_stats_parallel_group(self): return dist.group.WORLD
            def get_grad_norm(self):
                if self.mismatch: return float(rank + 1)
                grads = [self.main.grad] if self.main_excludes_mtp else [self.main.grad, self.mtp.grad]
                return cpu_grad_norm(grads, grad_stats_parallel_group=dist.group.WORLD)
            def has_grad_norm_group(self, group): return group == 'mtp'
            def get_grads_for_grad_norm(self, group=None):
                return [self.mtp.grad] if group == 'mtp' else [self.main.grad]
            def _uses_decoupled_grad(self, parameters): return False
            def step_with_ready_grads(self):
                if self.fail: raise RuntimeError('injected single update failure')
                self.main.data.add_(-self.main.grad)
                self.mtp.data.add_(-self.mtp.grad)
                self.updates += 1
                return True

        GuardedSingle = make_guarded_single_type(FakeSingle)
        for mode in ('ok', 'main_nan', 'main_inf', 'mtp_nan', 'mtp_inf',
                     'mtp_group_nan', 'mtp_group_inf', 'found', 'update_fail', 'norm_mismatch', 'identity_mismatch'):
            bad = mode.split('_')[-1]
            value = float(bad) if bad in ('nan', 'inf') and rank == 1 else 2.0
            opt = GuardedSingle(value if mode.startswith('main_') else 2.0,
                value if mode.startswith('mtp_') else 2.0,
                found=mode == 'found' and rank == 1,
                fail=mode == 'update_fail' and rank == 0,
                main_excludes_mtp=mode.startswith('mtp_group_'), mismatch=mode == 'norm_mismatch')
            if mode == 'identity_mismatch': opt.chain_guard_identity += str(rank)
            try:
                success, _, _ = opt.step()
                if mode == 'ok':
                    assert success and opt.updates == 1
                    assert 0 < abs(float(opt.main.item())) < 2.0
                elif mode == 'found':
                    assert not success and opt.updates == 0
                else:
                    raise AssertionError(f'{mode} should fail')
            except RuntimeError:
                assert mode not in ('ok', 'found')
                assert opt._single_poisoned and opt.optimizer.poisoned
                if mode != 'update_fail': assert opt.updates == 0
                else: assert opt.updates == (1 if rank == 1 else 0)
                for action in (lambda: opt.step(), lambda: opt.state_dict(),
                               lambda: opt.sharded_state_dict({})):
                    try: action()
                    except RuntimeError: pass
                    else: raise AssertionError('poisoned single optimizer allowed reuse/checkpoint')
        for method in ('prepare_grads', 'get_grad_norm', 'clip_grad_norm',
                       '_compute_grad_norms_by_group', 'step_with_ready_grads'):
            opt = GuardedSingle(2.0, 2.0)
            try:
                getattr(opt, method)(1.0) if method == 'clip_grad_norm' else getattr(opt, method)()
            except RuntimeError: pass
            else: raise AssertionError(f'out of order {method} accepted')
            assert opt._single_poisoned and opt.updates == 0
        active_single = GuardedSingle(2.0, 2.0)
        active_single._single_phase = 'clipped'
        for action in (lambda: active_single.state_dict(), lambda: active_single.sharded_state_dict({}),
                       lambda: active_single.load_state_dict({})):
            try: action()
            except RuntimeError: pass
            else: raise AssertionError('active optimizer allowed checkpoint access')
        print(f'rank {rank}: pinned native chain and single guarded scenarios passed', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    _run()
