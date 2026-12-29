import pytest
import torch

from qwen_sft.megatron.flash_next.cpu_adamw_overlap import (
    Bucket, Shard, _CudaRuntime, _execute, _nonoverlapping, _validate,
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


def test_differentiable_or_unrelated_optimizer_is_rejected_before_any_update():
    masters, _ = make_optimizer()
    parameter = masters[0]
    shard = Shard(parameter.detach().bfloat16(), torch.ones_like(parameter), parameter)
    buckets = [Bucket(0, (shard,))]
    for opt in (torch.optim.AdamW([parameter], differentiable=True), torch.optim.SGD([parameter], lr=.1)):
        before = parameter.clone()
        with pytest.raises(ValueError, match='ordinary PyTorch CPU AdamW'):
            _validate(opt, buckets, [torch.empty(7), torch.empty(7)])
        assert torch.equal(parameter, before)


class DeferredRuntime:
    """Simulate delayed DMA and detect a CPU overwrite of in-flight sources."""
    def __init__(self, fail=None):
        self.fail = fail
        self.events = []
        self.pending_d2h = []
        self.pending_h2d = []
        self.finished = False

    def copy_to_cpu(self, bucket, staging):
        self.events.append('queue_d2h')
        if self.fail == ('queue_d2h', len(self.pending_d2h)):
            raise RuntimeError('injected queue failure')
        job = [bucket, staging, False]
        self.pending_d2h.append(job)
        return job

    def wait_copy_to_cpu(self, job):
        index = next(i for i, candidate in enumerate(self.pending_d2h) if candidate is job)
        self.events.append('wait_d2h')
        if self.fail == ('wait_d2h', index):
            raise RuntimeError('injected wait failure')
        offset = 0
        for shard in job[0].shards:
            count = shard.grad.numel()
            job[1][offset:offset + count].view_as(shard.grad).copy_(shard.grad)
            offset += count
        job[2] = True

    def copy_to_device(self, bucket):
        self.events.append('queue_h2d')
        index = len(self.pending_h2d)
        if self.fail == ('queue_h2d', index):
            raise RuntimeError('injected h2d failure')
        for shard in bucket.shards:
            self.pending_h2d.append((shard, shard.master.clone()))

    def finish(self):
        self.events.append('finish')
        self.finished = True
        for shard, original_master in self.pending_h2d:
            assert torch.equal(shard.master, original_master), 'DMA source modified in flight'
            shard.weight.copy_(shard.master)
        if self.fail == ('finish', 0):
            raise RuntimeError('injected finish failure')


def _small_buckets(masters):
    shards = [Shard(p.detach().bfloat16().clone(), torch.ones_like(p) * (i + 1), p)
              for i, p in enumerate(masters)]
    return [Bucket(0, (shards[0],)), Bucket(0, (shards[1],)),
            Bucket(0, (shards[2],)), Bucket(1, (shards[3],)), Bucket(1, (shards[4],))]


def test_deferred_dma_keeps_staging_and_master_sources_valid():
    ref, reference = make_optimizer()
    masters, optimizer = make_optimizer()
    buckets = _small_buckets(masters)
    for i, p in enumerate(ref):
        p.grad = torch.ones_like(p) * (i + 1)
    reference.step()
    runtime = DeferredRuntime()
    with torch.no_grad():
        _execute(optimizer, buckets, [torch.empty(16), torch.empty(16)], runtime)
    assert runtime.finished
    for p, expected, bucket in zip(masters, ref, buckets, strict=True):
        assert torch.equal(p, expected)
        assert torch.equal(bucket.shards[0].weight, expected.bfloat16())
    assert runtime.events.count('wait_d2h') == 5


@pytest.mark.parametrize('fail', [
    ('queue_d2h', 0), ('queue_d2h', 1), ('wait_d2h', 0), ('wait_d2h', 1),
    ('queue_h2d', 0), ('queue_h2d', 1), ('finish', 0),
])
def test_transfer_failures_always_drain_and_restore_references(fail):
    masters, opt = make_optimizer()
    originals = [group['params'] for group in opt.param_groups]
    runtime = DeferredRuntime(fail=fail)
    with pytest.raises(RuntimeError, match='injected'), torch.no_grad():
        _execute(opt, _small_buckets(masters), [torch.empty(16), torch.empty(16)], runtime)
    assert runtime.finished
    assert all(group['params'] is old for group, old in zip(opt.param_groups, originals, strict=True))
    assert all(master.grad is None for master in masters)


def test_cuda_drain_attempts_both_streams_after_an_error():
    events = []

    class Stream:
        def __init__(self, name, fail):
            self.name = name
            self.fail = fail

        def synchronize(self):
            events.append(self.name)
            if self.fail:
                raise RuntimeError('injected stream error')

    runtime = object.__new__(_CudaRuntime)
    runtime.d2h = Stream('d2h', True)
    runtime.h2d = Stream('h2d', True)
    with pytest.raises(RuntimeError, match='injected stream error'):
        runtime.finish()
    assert events == ['d2h', 'h2d']
