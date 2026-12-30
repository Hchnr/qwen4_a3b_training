"""WORLD4 synthetic contract, no pretrained parameters and no GPU."""
from types import SimpleNamespace

from qwen_sft.megatron.ep_ngram import trainable_lookup

import torch
import torch.distributed as dist

from flash_next_frozen_lookup_gloo import frozen_row_lookup


def main():
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    group = dist.new_group(ranks=list(range(4)), backend='gloo')
    assert group is not dist.group.WORLD
    rows, width = 5, 7
    full = torch.arange(4 * rows * width, dtype=torch.float32).reshape(4 * rows, width).to(torch.bfloat16)
    local = full[rank * rows:(rank + 1) * rows].clone()
    original = local.clone()
    # Directly execute the project's existing PP1 lookup over the same four
    # owners. No HF table or production checkpoint is read by this contract.
    native = SimpleNamespace(ep_size=4, ep_group=group, local_num_embeddings=rows,
                             embedding_dim=width, weight=local,
                             _qwen_sft_deduplicate_requests=True)
    cases = [
        [[0, 4, 5, 9, 10, 14, 15, 19], [19, 0, 19], [], [2, 2, 1, 0]],
        [[], [], [], []],
        [[5, 5, 5], [5, 5], [5], [5, 5, 5, 5]],
        [[19], [14], [9], [4]],
    ]
    for c in cases:
        ids = torch.tensor(c[rank], dtype=torch.int64)
        got = frozen_row_lookup(local, ids, group=group)
        expected = full.index_select(0, ids)
        existing = trainable_lookup(native, ids)
        assert torch.equal(got, existing), (rank, ids, got, existing)
        assert torch.equal(got, expected), (rank, ids, got, expected)
        assert torch.equal(local, original) and not got.requires_grad
        # The table is frozen; gradients of a trainable consumer must match.
        a = torch.arange(width * 3, dtype=torch.float32).reshape(width, 3).requires_grad_()
        b = a.detach().clone().requires_grad_()
        d = a.detach().clone().requires_grad_()
        (got.float() @ a).square().sum().backward()
        (expected.float() @ b).square().sum().backward()
        (existing.float() @ d).square().sum().backward()
        assert torch.equal(a.grad, b.grad) and torch.equal(a.grad, d.grad)
    ids2 = torch.tensor([[rank, rank + 4], [rank + 8, rank + 12]], dtype=torch.int64)
    got2 = frozen_row_lookup(local, ids2, group=group)
    existing2 = trainable_lookup(native, ids2)
    assert got2.shape == (2, 2, width) and torch.equal(got2, existing2)
    # Only one group member supplies a bad argument. All must reject before
    # entering the next collective; successful group reuse is checked below.
    for case in ('negative', 'high', 'float', 'shape', 'trainable', 'noncontiguous'):
        ids = torch.tensor([0, 19], dtype=torch.int64)
        table = local
        if rank == 2:
            if case == 'negative': ids = torch.tensor([-1], dtype=torch.int64)
            elif case == 'high': ids = torch.tensor([20], dtype=torch.int64)
            elif case == 'float': ids = ids.float()
            elif case == 'shape': table = local[:, :6].contiguous()
            elif case == 'trainable': table = local.clone().requires_grad_()
            elif case == 'noncontiguous': ids = torch.arange(4, dtype=torch.int64)[::2]
        try:
            frozen_row_lookup(table, ids, group=group)
        except ValueError as exc:
            assert 'preflight failed' in str(exc)
        else:
            raise AssertionError(f'{case} unexpectedly accepted on rank {rank}')
        recovered = frozen_row_lookup(local, torch.tensor([rank * rows], dtype=torch.int64), group=group)
        assert torch.equal(recovered, full[rank * rows:rank * rows + 1])
    dist.barrier(group=group)
    print(f'rank {rank}: frozen stage owner lookup synthetic contract PASS', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
