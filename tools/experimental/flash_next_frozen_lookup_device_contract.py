"""Pre-registered synthetic 4-owner CPU/Gloo or optional CUDA/NCCL contract.

The imported project reference must match the pinned hashes below. This is not
an integration test of a PLE module, FSDP, model, checkpoint, or pipeline.
"""
import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import qwen_sft.megatron.ep_ngram as reference_lookup
import qwen_sft.megatron.host_engram as reference_host
from flash_next_frozen_lookup_gloo import frozen_row_lookup


REFERENCE_SHA256 = {
    'ep_ngram': '857ed19cf4ad1dba808e7d04e8515c37653a942c49a89ba41847e968aff29506',
    'host_engram': '4d4cefa3fda5405b1804fb36d07983e9b1e50657d239d459618cfcd727c55054',
}


def source_hash(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('gloo', 'nccl'), required=True)
    args = parser.parse_args()
    assert source_hash(reference_lookup) == REFERENCE_SHA256['ep_ngram']
    assert source_hash(reference_host) == REFERENCE_SHA256['host_engram']
    if args.backend == 'nccl':
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        device = torch.device('cuda', torch.cuda.current_device())
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        device = torch.device('cpu')
    dist.init_process_group(args.backend)
    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    group = dist.new_group(ranks=list(range(4)), backend=args.backend)
    rows, width = 5, 7
    full = torch.arange(4 * rows * width, dtype=torch.float32).reshape(4 * rows, width).bfloat16()
    local = full[rank * rows:(rank + 1) * rows].clone()
    original = local.clone()
    native = SimpleNamespace(ep_size=4, ep_group=group, local_num_embeddings=rows,
                             embedding_dim=width, weight=local,
                             _qwen_sft_deduplicate_requests=True,
                             _frozen_host_engram_owner=reference_host.FrozenHostEngramOwner(local))
    cases = [
        [[0, 4, 5, 9, 10, 14, 15, 19], [19, 0, 19], [], [2, 2, 1, 0]],
        [[], [], [], []],
        [[5, 5, 5], [5, 5], [5], [5, 5, 5, 5]],
        [[19], [14], [9], [4]],
    ]
    for case_index, case in enumerate(cases):
        ids = torch.tensor(case[rank], dtype=torch.int64, device=device)
        # Existing path A/A precedes A/B. For each consumer, repeat the same
        # operation from the same BF16 starting weights and compare bitwise.
        ref_a = reference_lookup.trainable_lookup(native, ids)
        ref_b = reference_lookup.trainable_lookup(native, ids)
        got = frozen_row_lookup(local, ids, group=group)
        expected = full.index_select(0, ids.cpu()).to(device)
        assert torch.equal(ref_a, ref_b), (rank, case_index, 'AA output')
        assert torch.equal(ref_a, got) and torch.equal(got, expected), (rank, case_index, 'AB output')
        assert torch.equal(local, original) and not got.requires_grad
        gradients = []
        for values in (ref_a, ref_b, got):
            param = torch.arange(width * 3, device=device, dtype=torch.float32).reshape(width, 3).bfloat16()
            param.requires_grad_()
            (values @ param).float().square().sum().backward()
            gradients.append(param.grad.detach().clone())
        assert torch.equal(gradients[0], gradients[1]), (rank, case_index, 'AA gradient')
        assert torch.equal(gradients[0], gradients[2]), (rank, case_index, 'AB gradient')
    ids2 = torch.tensor([[rank, rank + 4], [rank + 8, rank + 12]], dtype=torch.int64, device=device)
    assert torch.equal(frozen_row_lookup(local, ids2, group=group),
                       reference_lookup.trainable_lookup(native, ids2))
    for case in ('negative', 'high', 'float', 'shape', 'trainable', 'noncontiguous'):
        ids = torch.tensor([0, 19], dtype=torch.int64, device=device)
        table = local
        if rank == 2:
            if case == 'negative': ids = torch.tensor([-1], dtype=torch.int64, device=device)
            elif case == 'high': ids = torch.tensor([20], dtype=torch.int64, device=device)
            elif case == 'float': ids = ids.float()
            elif case == 'shape': table = local[:, :6].contiguous()
            elif case == 'trainable': table = local.clone().requires_grad_()
            elif case == 'noncontiguous': ids = torch.arange(4, dtype=torch.int64, device=device)[::2]
        try:
            frozen_row_lookup(table, ids, group=group)
        except ValueError as exc:
            assert 'preflight failed' in str(exc)
        else:
            raise AssertionError(f'{case} unexpectedly accepted on rank {rank}')
        ids = torch.tensor([rank * rows], dtype=torch.int64, device=device)
        assert torch.equal(frozen_row_lookup(local, ids, group=group),
                           full[rank * rows:rank * rows + 1].to(device))
    if args.backend == 'nccl':
        torch.cuda.synchronize(device)
    dist.barrier(group=group)
    print(f'rank {rank}: {args.backend} frozen host lookup A/A and A/B PASS', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
