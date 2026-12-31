"""Small CPU WORLD4/EP2/EDP2 transfer check; not GPU/FSDP validation."""
from datetime import timedelta
import os
import random

import torch
import torch.distributed as dist

from qwen_sft.megatron.flash_next.expert_placement_reference import ExpertPlacement
from tools.experimental import flash_next_static_owner_ep8 as adapter


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only contract')
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=30))
    rank = dist.get_rank()
    adapter.EXPERTS, adapter.EP, adapter.WORLD = 16, 2, 4
    try:
        eps = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        edps = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        ep_rank = rank % 2
        for seed in range(3):
            order = list(range(16))
            random.Random(seed).shuffle(order)
            placement = ExpertPlacement(tuple(order), 2)
            parameters = [torch.nn.Parameter(torch.full((3, 4), ep_rank * 8 + i, dtype=torch.bfloat16))
                          for i in range(8)]
            identities = [id(value) for value in parameters]
            adapter._redistribute(parameters, placement, eps[rank // 2], edps[ep_rank], ep_rank)
            assert identities == [id(value) for value in parameters]
            for value, logical in zip(parameters, placement.logical_ids_for_rank(ep_rank), strict=True):
                assert torch.equal(value, torch.full_like(value, logical))
        dist.barrier()
        print(f'rank={rank} PASS', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
