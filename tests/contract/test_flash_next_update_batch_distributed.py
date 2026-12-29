"""Verify global denominators and coordinated failures with real Gloo ranks."""
import os
from pathlib import Path
import subprocess
import sys


def test_two_rank_update_buffer():
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve())], check=True, timeout=120,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'})


def run_rank():
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from qwen_sft.data.loader import Fetched, TransactionalLoader
    from qwen_sft.data.schedule import SourceSchedule
    from qwen_sft.megatron.flash_next.update_batch import LossCounts, UpdateBatchBuffer

    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        def make_loader(bad=None):
            def fetch(candidate):
                # Rank 1 has an additional supervised token and, in the negative
                # case, a forbidden supervised token in the padding segment.
                mask = [0, 1, 1, rank, int(bad == 'padding' and rank == 1)]
                b = SimpleNamespace(input_ids=torch.zeros((1, 5), dtype=torch.long),
                                    loss_mask=torch.tensor([mask], dtype=torch.float32),
                                    lengths=SimpleNamespace(physical=4), segment_lengths=(4, 1),
                                    pixel_values=torch.ones((4, 8)), image_grid_thw=torch.tensor([[1, 2, 2]]))
                if bad == 'image' and rank == 1:
                    b.pixel_values = torch.empty((0, 8))
                return Fetched(b, str(candidate.global_id), 0, {})
            return TransactionalLoader(SourceSchedule([1], seed=7), [[(i * 10, 10) for i in range(8)]], fetch,
                                       dp_rank=rank, dp_size=2, grad_accumulation=3,
                                       fingerprints={'test': 'v1'})
        loader = make_loader()
        queue = UpdateBatchBuffer(loader, accumulation=3, dp_group=dist.group.WORLD,
                                  reduction_device='cpu', trunk_qsa_layers=2)
        assert queue.begin_update() == LossCounts(15, 15, (6, 6, 0))
        for _ in range(3):
            next(queue)
        loader.commit_update(1)
        queue.finish_update()
        loader.close()
        for case in ('padding', 'image'):
            loader = make_loader(bad=case)
            queue = UpdateBatchBuffer(loader, accumulation=3, dp_group=dist.group.WORLD, reduction_device='cpu')
            try:
                queue.begin_update()
            except RuntimeError as exc:
                assert 'staging failed' in str(exc)
            else:
                raise AssertionError('bad input on one rank did not abort both ranks')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_rank()
