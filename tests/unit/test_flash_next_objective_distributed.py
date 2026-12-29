"""Check the three numerators across real Gloo ranks and microbatches."""

import os
from pathlib import Path
import subprocess
import sys


def test_two_rank_unequal_token_counts():
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                    '--nproc-per-node=2', str(Path(__file__).resolve())],
                   env=env, check=True, timeout=120)


def _distributed():
    import torch
    import torch.distributed as dist
    from qwen_sft.megatron.flash_next.objective import mixed_loss_numerator

    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        for ga in (1, 3):
            # CE, MTP and two QSA losses deliberately have different counts.
            batches = [(r, s, 1 + r + s, 1 + (r + s) % 2, 2 + r, 3 + s)
                       for r in range(2) for s in range(ga)]
            counts = [sum(row[i] for row in batches) for i in range(2, 6)]
            x = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
            for r, s, c, m, k1, k2 in batches:
                if r != rank:
                    continue
                # Different coefficients make averaging each rank incorrect.
                mixed_loss_numerator(c * (x-(r+1))**2, m * (x-(s+2))**2,
                                     [k1 * (x-3)**2, k2 * (x+1)**2],
                                     ce_tokens=counts[0], mtp_tokens=counts[1],
                                     kl_tokens=counts[2:]).backward()
            dist.all_reduce(x.grad)
            x.grad.div_(counts[0])
            y = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
            ce = sum(c * (y-(r+1))**2 for r,s,c,m,k1,k2 in batches) / counts[0]
            mtp = sum(m * (y-(s+2))**2 for r,s,c,m,k1,k2 in batches) / counts[1]
            kl1 = sum(k1 * (y-3)**2 for r,s,c,m,k1,k2 in batches) / counts[2]
            kl2 = sum(k2 * (y+1)**2 for r,s,c,m,k1,k2 in batches) / counts[3]
            (ce + 0.1*mtp + 0.01*(kl1+kl2)/2).backward()
            torch.testing.assert_close(x.grad, y.grad, atol=1e-12, rtol=1e-12)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    _distributed()
