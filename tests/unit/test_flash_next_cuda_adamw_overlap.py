import copy

import pytest
import torch

from qwen_sft.megatron.flash_next.cpu_adamw_overlap import Bucket, Shard, overlap_bucket_updates

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def create():
    shapes = (997, 4097, 7001, 1023, 2051, 3073)
    weights = [torch.linspace(-.2, .3, n, device='cuda', dtype=torch.float32).bfloat16()
               for n in shapes]
    masters = [torch.empty(w.shape, dtype=torch.float32, pin_memory=True) for w in weights]
    for master, weight in zip(masters, weights, strict=True):
        master.copy_(weight)
    torch.cuda.synchronize()
    groups = [{'params': masters[:3], 'weight_decay': .1},
              {'params': masters[3:], 'weight_decay': 0.}]
    opt = torch.optim.AdamW(groups, lr=.003, betas=(.8, .97), eps=1e-8, fused=True)
    return weights, masters, opt


def baseline(weights, masters, optimizer, gradients):
    refs = []
    for master, grad in zip(masters, gradients, strict=True):
        if grad is None:
            continue
        host = torch.empty_like(master, pin_memory=True)
        host.copy_(grad, non_blocking=True)
        master.grad = host
        refs.append(host)
    torch.cuda.synchronize()
    optimizer.step()
    for weight, master, grad in zip(weights, masters, gradients, strict=True):
        if grad is not None:
            weight.copy_(master, non_blocking=True)
        master.grad = None
    torch.cuda.synchronize()


def test_overlapped_matches_reference_with_real_cuda_streams():
    weights, masters, opt = create()
    refweights, refmasters, refopt = create()
    staging = [torch.empty(10000, dtype=torch.float32, pin_memory=True) for _ in range(2)]
    producer = torch.cuda.Stream()
    for step in range(5):
        with torch.cuda.stream(producer):
            gradients = [torch.arange(w.numel(), device='cuda', dtype=torch.float32).mul_(1e-6 * (i + step + 1))
                         for i, w in enumerate(weights)]
        torch.cuda.current_stream().wait_stream(producer)
        if step % 2:
            gradients[-1] = None
        shards = [None if g is None else Shard(w, g, m)
                  for w, g, m in zip(weights, gradients, masters, strict=True)]
        buckets = [Bucket(0, (shards[0], shards[1])), Bucket(0, (shards[2],)),
                   Bucket(1, tuple(s for s in shards[3:] if s is not None))]
        with torch.no_grad():
            baseline(refweights, refmasters, refopt, gradients)
            overlap_bucket_updates(opt, buckets, staging)
        for w, rw, m, rm in zip(weights, refweights, masters, refmasters, strict=True):
            assert torch.equal(w, rw)
            assert torch.equal(m, rm)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(opt.state[m][key], refopt.state[rm][key])


def test_overlapping_cuda_shards_rejected_before_updating():
    weights, masters, opt = create()
    grad = torch.ones_like(weights[0], dtype=torch.float32)
    shard = Shard(weights[0], grad, masters[0])
    staging = [torch.empty(10000, pin_memory=True) for _ in range(2)]
    with pytest.raises(ValueError, match='duplicated'):
        overlap_bucket_updates(opt, [Bucket(0, (shard,)), Bucket(0, (shard,))], staging)
    assert all(not state for state in opt.state.values())
