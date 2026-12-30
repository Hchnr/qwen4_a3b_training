"""Two-rank AdamW ownership test. CUDA/NCCL is opt-in and diagnostic-only.

CPU:  CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python -m unittest discover -s tests/unit -p test_flash_next_optimizer_owner_grouped_proto.py -v
GPU:  FLASH_OWNER_TEST_DEVICE=cuda PYTHONPATH=. python -m unittest discover -s tests/unit -p test_flash_next_optimizer_owner_grouped_proto.py -v
The GPU mode uses logical devices 0 and 1 and must only run on an idle pair.
"""
import os
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tools.flash_next_optimizer_owner_grouped_proto import OwnerAdamWGroupedPrototype
from tools.flash_next_optimizer_owner_mock import Parameter, _slice


def _run_rank(rank, path, device_name):
    torch.set_num_threads(1)
    if device_name == 'cuda':
        torch.cuda.set_device(rank)
        device = torch.device('cuda', rank)
        backend = 'nccl'
    else:
        device = torch.device('cpu')
        backend = 'gloo'
    dist.init_process_group(backend, init_method='file://' + path, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        sizes = (7, 1, 11, 17) if rank == 0 else (4, 9, 3, 12)
        torch.manual_seed(813 + rank)
        values = [torch.randn(n, dtype=torch.bfloat16) for n in sizes]
        values[0][0] = 1.0078125
        values[1][0] = -0.00390625
        params = [Parameter('a', values[0].to(device), 0.01, 0.1),
                  Parameter('b', values[1].to(device), 0.003, 0.0, (0.8, 0.98)),
                  Parameter('c', values[2].to(device), 0.002, 0.2),
                  Parameter('d', values[3].to(device), 0.01, 0.1)]
        # Compare to the currently used CPU FP32 fused AdamW, not only GPU AdamW.
        refs = {p.name: torch.nn.Parameter(p.value.detach().cpu().float().clone()) for p in params}
        refopt = {p.name: torch.optim.AdamW([refs[p.name]], lr=p.lr, weight_decay=p.weight_decay,
                                           betas=p.betas, eps=p.eps, fused=True) for p in params}
        owner = OwnerAdamWGroupedPrototype(params, device=device)
        assert any(len(group['params']) > 1 for group in owner._optimizer.param_groups)
        # Synchronized preflight: one bad rank is rejected by every rank.
        bad = {p.name: torch.zeros_like(p.value, dtype=torch.float32) for p in params}
        if rank == 0:
            bad['a'] = bad['a'].to(torch.float64)
        try:
            owner.step(bad)
            raise AssertionError('invalid gradient was accepted')
        except ValueError as exc:
            assert 'preflight failed' in str(exc)
        max_master_error = max_moment_error = max_bf16_error = 0.0
        skipped = 0
        saw_multi_tensor_fused = False
        for step in range(100):
            gradients = {}
            for i, p in enumerate(params):
                if (step + rank + i) % 5 == 0:
                    gradients[p.name] = None
                else:
                    g = torch.arange(p.value.numel(), dtype=torch.float32).reshape(p.value.shape)
                    gradients[p.name] = ((g - 3) * 0.003 + (step + 1) * (i + 1) * 0.0007)
            # One rank sees a non-finite gradient; all ranks must skip the step.
            if step == 37 and rank == 0:
                gradients['a'] = torch.full_like(refs['a'], float('nan'))
            norm2 = torch.zeros((), dtype=torch.float64, device=device)
            for g in gradients.values():
                if g is not None:
                    norm2 += g.to(device=device, dtype=torch.float64).square().sum()
            dist.all_reduce(norm2, op=dist.ReduceOp.SUM)
            norm = norm2.sqrt().item()
            if not torch.isfinite(torch.tensor(norm)):
                skipped += 1
            else:
                scale = min(1.0, 1.0 / (norm + 1e-6))
                clipped = {name: None if g is None else g.mul(scale) for name, g in gradients.items()}
                for p in params:
                    refs[p.name].grad = clipped[p.name]
                    refopt[p.name].step()
                    refs[p.name].grad = None
                with patch.object(torch, '_fused_adamw_', wraps=torch._fused_adamw_) as fused:
                    owner.step({name: None if g is None else g.to(device) for name, g in clipped.items()})
                saw_multi_tensor_fused |= any(len(call.args[0]) > 1 for call in fused.call_args_list)
            # Snapshot state on CPU before serializing metadata, including on NCCL.
            local_owner = {}
            for key, master in owner._owner_state.items():
                state = owner._optimizer.state.get(master, {})
                local_owner[key] = (master.detach().cpu().clone(), {k: v.detach().cpu().clone() for k, v in state.items()})
            all_owners = [None, None]
            dist.all_gather_object(all_owners, local_owner)
            for p in params:
                result = p.value.detach().cpu()
                expected_bf16 = refs[p.name].detach().bfloat16()
                max_bf16_error = max(max_bf16_error, float((result.float() - expected_bf16.float()).abs().max()))
                torch.testing.assert_close(result, expected_bf16, rtol=0.008, atol=0.0001)
                refstate = refopt[p.name].state.get(refs[p.name], {})
                for owner_rank in range(2):
                    start, end = _slice(p.value.numel(), owner_rank, 2)
                    if start == end:
                        assert (rank, p.name) not in all_owners[owner_rank]
                        continue
                    master, state = all_owners[owner_rank][rank, p.name]
                    expected = refs[p.name].detach()[start:end]
                    max_master_error = max(max_master_error, float((master - expected).abs().max()))
                    torch.testing.assert_close(master, expected, rtol=2e-4, atol=5e-7)
                    assert state.keys() == refstate.keys()
                    for key in state:
                        expected = refstate[key] if key == 'step' else refstate[key][start:end]
                        if key != 'step':
                            max_moment_error = max(max_moment_error, float((state[key] - expected).abs().max()))
                        torch.testing.assert_close(state[key], expected, rtol=2e-4, atol=5e-7)
        assert skipped == 1
        assert saw_multi_tensor_fused, 'expected a fused AdamW invocation with multiple parameters'
        print(f'rank={rank} backend={backend} steps=100 skipped_nonfinite={skipped} '
              f'max_abs_master={max_master_error:.9g} max_abs_moment={max_moment_error:.9g} '
              f'max_abs_bf16={max_bf16_error:.9g}', flush=True)
    finally:
        dist.destroy_process_group()


class GroupedOwnerPrototypeTest(unittest.TestCase):
    def test_two_rank_updates_and_states(self):
        device_name = os.environ.get('FLASH_OWNER_TEST_DEVICE', 'cpu')
        if device_name not in ('cpu', 'cuda'):
            raise ValueError('FLASH_OWNER_TEST_DEVICE must be cpu or cuda')
        if device_name == 'cuda' and torch.cuda.device_count() < 2:
            self.fail('the explicitly requested NCCL test needs two idle visible GPUs')
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'rendezvous')
            mp.spawn(_run_rank, args=(path, device_name), nprocs=2, join=True)


if __name__ == '__main__':
    unittest.main()
