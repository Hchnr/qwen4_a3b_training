import pytest
import torch

from qwen_sft.megatron.flash_next.cpu_adamw_overlap import (
    Bucket, Shard, _execute, _nonoverlapping,
)


class SynchronousRuntime:
    """Exercise scheduling and AdamW math on CPU, not CUDA stream semantics."""
    def __init__(self):
        self.events = []
        self.next_event = 0

    def copy_to_cpu(self, bucket, staging):
        event = self.next_event
        self.next_event += 1
        self.events.append(('d2h', event))
        offset = 0
        for shard in bucket.shards:
            count = shard.grad.numel()
            staging[offset:offset + count].view_as(shard.grad).copy_(shard.grad)
            offset += count
        return event

    def wait_copy_to_cpu(self, event):
        self.events.append(('wait', event))

    def copy_to_device(self, bucket):
        self.events.append(('h2d', bucket.group))
        for shard in bucket.shards:
            shard.weight.copy_(shard.master)

    def finish(self):
        self.events.append(('finish',))


def make_optimizer():
    masters = [torch.nn.Parameter(torch.linspace(-.2, .3, n) + i * .1)
               for i, n in enumerate((7, 9, 13, 5, 11))]
    opt = torch.optim.AdamW([{'params': masters[:3], 'weight_decay': .1},
                             {'params': masters[3:], 'weight_decay': 0.}],
                            lr=.003, betas=(.8, .97), eps=1e-8, fused=True)
    return masters, opt


def test_double_buffer_matches_fused_adamw_across_multiple_groups_and_steps():
    ref, reference = make_optimizer()
    masters, optimizer = make_optimizer()
    weights = [master.detach().bfloat16().clone() for master in masters]
    buffers = [torch.empty(16), torch.empty(16)]
    for step in range(4):
        gradients = [torch.linspace(-.03, .08, p.numel()) * (1 + i + step)
                     for i, p in enumerate(masters)]
        # Omit the last parameter entirely on alternate steps.
        if step % 2:
            gradients[-1] = None
        for p, grad in zip(ref, gradients, strict=True):
            p.grad = grad
        reference.step()
        shards = [None if grad is None else Shard(w, grad, p)
                  for w, grad, p in zip(weights, gradients, masters, strict=True)]
        buckets = [Bucket(0, (shards[0], shards[1])), Bucket(0, (shards[2],)),
                   Bucket(1, tuple(s for s in shards[3:] if s is not None))]
        runtime = SynchronousRuntime()
        with torch.no_grad():
            _execute(optimizer, buckets, buffers, runtime)
        for r, p, weight in zip(ref, masters, weights, strict=True):
            assert torch.equal(r, p)
            assert torch.equal(r.bfloat16(), weight)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(reference.state[r][key], optimizer.state[p][key])
        assert runtime.events[:3] == [('d2h', 0), ('wait', 0), ('d2h', 1)]
        assert runtime.events[-1] == ('finish',)
        assert all(p.grad is None for p in masters)


def test_failure_drains_transfers_and_restores_groups(monkeypatch):
    masters, optimizer = make_optimizer()
    originals = [group['params'] for group in optimizer.param_groups]
    shards = [Shard(p.detach().bfloat16(), torch.ones_like(p), p) for p in masters]
    buckets = [Bucket(0, (shards[0],)), Bucket(0, (shards[1],))]
    runtime = SynchronousRuntime()

    def fail():
        raise RuntimeError('injected failure')

    monkeypatch.setattr(optimizer, 'step', fail)
    with pytest.raises(RuntimeError, match='injected failure'), torch.no_grad():
        _execute(optimizer, buckets, [torch.empty(16), torch.empty(16)], runtime)
    assert runtime.events == [('d2h', 0), ('wait', 0), ('d2h', 1), ('finish',)]
    assert all(group['params'] is original for group, original in zip(optimizer.param_groups, originals))
    assert all(p.grad is None for p in masters)


def test_overlap_check_handles_flat_views_and_different_sizes():
    storage = torch.empty(32)
    _nonoverlapping([storage[:8], storage[8:]], 'views')
    with pytest.raises(ValueError, match='overlapping views storage'):
        _nonoverlapping([storage[:9], storage[8:]], 'views')
