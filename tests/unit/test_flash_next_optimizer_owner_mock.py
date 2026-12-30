"""Exercise the CPU ownership prototype only; no GPU performance claims."""
import os
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tools.flash_next_optimizer_owner_mock import OwnerAdamWMock, Parameter, _slice


def _run_rank(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + path, rank=rank, world_size=2)
    try:
        sizes = (7, 1, 11) if rank == 0 else (4, 9, 3)
        torch.manual_seed(10 + rank)
        params = [Parameter('a', torch.randn(sizes[0], dtype=torch.bfloat16), 0.01, 0.1),
                  Parameter('b', torch.randn(sizes[1], dtype=torch.bfloat16), 0.003, 0.0, (0.8, 0.98)),
                  Parameter('c', torch.randn(sizes[2], dtype=torch.bfloat16), 0.002, 0.2)]
        refs = {p.name: torch.nn.Parameter(p.value.float().clone()) for p in params}
        opt = {p.name: torch.optim.AdamW([refs[p.name]], lr=p.lr, weight_decay=p.weight_decay,
                                        betas=p.betas, eps=p.eps, fused=True) for p in params}
        prototype = OwnerAdamWMock(params)
        # A fault on only one rank must be reported by both before all-to-all.
        bad = {p.name: torch.zeros_like(p.value, dtype=torch.float32) for p in params}
        if rank == 0:
            bad['a'] = bad['a'].to(torch.float64)
        try:
            prototype.step(bad)
            raise AssertionError('bad gradient was accepted')
        except ValueError as exc:
            assert 'preflight failed' in str(exc)
        for step in range(20):
            grads = {}
            for i, p in enumerate(params):
                # Different ranks/parameters have different optimizer step counts.
                if (step + rank + i) % 4 == 0:
                    grads[p.name] = None
                else:
                    grads[p.name] = torch.arange(p.value.numel(), dtype=torch.float32).reshape(p.value.shape) * 0.03 + (step + 1) * (i + 1) * 0.007
                refs[p.name].grad = grads[p.name]
                opt[p.name].step()
                refs[p.name].grad = None
            prototype.step(grads)
            for p in params:
                torch.testing.assert_close(p.value, refs[p.name].detach().bfloat16(), rtol=0, atol=0)
            local_owner = {}
            for key, (master, owner_opt) in prototype._owner_state.items():
                state = owner_opt.state.get(master, {})
                local_owner[key] = (master.detach().clone(), {k: v.clone() for k, v in state.items()})
            owners = [None, None]
            dist.all_gather_object(owners, local_owner)
            for p in params:
                ref_state = opt[p.name].state.get(refs[p.name], {})
                for owner in range(2):
                    start, end = _slice(p.value.numel(), owner, 2)
                    if start == end:
                        assert (rank, p.name) not in owners[owner]
                        continue
                    master, state = owners[owner][rank, p.name]
                    # Fused kernels may round differently when a tensor is split;
                    # retain FP32 tolerance even though the formula is unchanged.
                    torch.testing.assert_close(master, refs[p.name].detach()[start:end], rtol=1e-6, atol=1e-9)
                    assert state.keys() == ref_state.keys()
                    for k in state:
                        expected = ref_state[k] if k == 'step' else ref_state[k][start:end]
                        torch.testing.assert_close(state[k], expected, rtol=1e-6, atol=1e-9)
    finally:
        dist.destroy_process_group()


class OwnerMockTest(unittest.TestCase):
    def test_two_rank_updates_and_states(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'rendezvous')
            mp.spawn(_run_rank, args=(path,), nprocs=2, join=True)


if __name__ == '__main__':
    unittest.main()
