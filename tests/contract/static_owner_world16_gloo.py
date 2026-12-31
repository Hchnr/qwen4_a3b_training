"""CPU WORLD16/EP8/EDP2 transfer contract, not actual Megatron or CUDA."""
from datetime import timedelta
import os
from pathlib import Path
import random
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.expert_placement_reference import ExpertPlacement
from tools.experimental import flash_next_static_owner_ep8 as adapter


def encoded_expert(logical):
    # Both coordinates are exactly representable in BF16 and jointly unique.
    return torch.tensor([logical // 64, logical % 64], dtype=torch.bfloat16).repeat(6).reshape(3, 4)


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous,
                            rank=rank, world_size=16, timeout=timedelta(seconds=60))
    try:
        eps = [dist.new_group(list(range(node * 8, node * 8 + 8))) for node in range(2)]
        edps = [dist.new_group([i, i + 8]) for i in range(8)]
        ep_rank = rank % 8
        orders = [list(range(512)), list(reversed(range(512)))]
        for seed in range(3):
            order = list(range(512))
            random.Random(seed).shuffle(order)
            orders.append(order)
        for order in orders:
            placement = ExpertPlacement(tuple(order), 8)
            params = [torch.nn.Parameter(encoded_expert(ep_rank * 64 + i))
                      for i in range(64)]
            ids = [id(parameter) for parameter in params]
            adapter._redistribute(params, placement, eps[rank // 8], edps[ep_rank], ep_rank)
            assert ids == [id(parameter) for parameter in params]
            for value, logical in zip(params, placement.logical_ids_for_rank(ep_rank), strict=True):
                assert torch.equal(value, encoded_expert(logical))
            loss = sum(value.float().sum() for value in params)
            loss.backward()
            assert all(torch.equal(value.grad, torch.ones_like(value)) for value in params)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only contract')
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='owner-world16-gloo-') as directory:
        rendezvous = str(Path(directory) / 'store')
        mp.start_processes(worker, args=(rendezvous,), nprocs=16, join=True, start_method='fork')
    print('WORLD16 EP8 EDP2 CPU transfer PASS', flush=True)


if __name__ == '__main__':
    main()
