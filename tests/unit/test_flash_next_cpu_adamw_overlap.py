"""CPU contracts for the diagnostic-only double-buffered update scheduler."""

import pytest
import torch

from qwen_sft.megatron.flash_next.cpu_adamw_overlap import Bucket, Shard, _execute


class CopyRuntime:
    def __init__(self):
        self.events = []

    def copy_to_cpu(self, bucket, staging):
        self.events.append(('d2h', bucket.group))
        offset = 0
        for shard in bucket.shards:
            size = shard.grad.numel()
            staging[offset:offset + size].copy_(shard.grad.reshape(-1))
            offset += size
        return bucket

    def wait_copy_to_cpu(self, bucket):
        self.events.append(('wait', bucket.group))

    def copy_to_device(self, bucket):
        self.events.append(('h2d', bucket.group))
        for shard in bucket.shards:
            shard.weight.copy_(shard.master)

    def finish(self):
        self.events.append(('finish', None))


def test_pipeline_updates_match_torch_adamw_and_restore_groups():
    masters = [torch.tensor([1., 2.]), torch.tensor([3., 4.]), torch.tensor([5., 6.])]
    references = [x.clone() for x in masters]
    weights = [x.clone() for x in masters]
    gradients = [torch.tensor([.1, -.2]), torch.tensor([.2, -.3]), torch.tensor([.3, -.4])]
    options = dict(lr=.01, weight_decay=.1, betas=(.9, .95), eps=1e-8)
    optimizer = torch.optim.AdamW([{'params': masters[:2]}, {'params': masters[2:], 'lr': .02}], **options)
    reference = torch.optim.AdamW([{'params': references[:2]}, {'params': references[2:], 'lr': .02}], **options)
    original_groups = [list(group['params']) for group in optimizer.param_groups]
    buckets = [Bucket(0, (Shard(weights[i], gradients[i], masters[i]),)) for i in range(2)]
    buckets.append(Bucket(1, (Shard(weights[2], gradients[2], masters[2]),)))
    runtime = CopyRuntime()
    for grad, ref in zip(gradients, references, strict=True):
        ref.grad = grad.clone()
    reference.step()
    with torch.no_grad():
        _execute(optimizer, buckets, [torch.empty(2), torch.empty(2)], runtime)
    for weight, master, ref in zip(weights, masters, references, strict=True):
        torch.testing.assert_close(weight, ref)
        torch.testing.assert_close(master, ref)
        assert master.grad is None
    assert all(group['params'] == saved for group, saved in zip(optimizer.param_groups, original_groups, strict=True))
    assert runtime.events == [('d2h', 0), ('wait', 0), ('d2h', 0), ('h2d', 0),
                              ('wait', 0), ('d2h', 1), ('h2d', 0), ('wait', 1),
                              ('h2d', 1), ('finish', None)]


def test_pipeline_drains_and_restores_after_failed_update(monkeypatch):
    master = torch.tensor([1., 2.])
    optimizer = torch.optim.AdamW([master], lr=.01)
    bucket = Bucket(0, (Shard(master.clone(), torch.ones(2), master),))
    runtime = CopyRuntime()
    def fail():
        raise RuntimeError('failed CPU update')
    monkeypatch.setattr(optimizer, 'step', fail)
    with torch.no_grad(), pytest.raises(RuntimeError, match='failed CPU update'):
        _execute(optimizer, [bucket], [torch.empty(2), torch.empty(2)], runtime)
    assert optimizer.param_groups[0]['params'] == [master]
    assert master.grad is None
    assert runtime.events[-1] == ('finish', None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA and pinned host memory')
def test_cuda_dma_matches_adamw_across_repeated_updates():
    from qwen_sft.megatron.flash_next.cpu_adamw_overlap import overlap_bucket_updates

    weights = [torch.tensor([i + .5, i + 1.5], device='cuda', dtype=torch.bfloat16) for i in range(3)]
    masters = [weight.float().cpu().pin_memory() for weight in weights]
    references = [master.clone() for master in masters]
    optimizer = torch.optim.AdamW(masters, lr=.01, weight_decay=.1, betas=(.9, .95))
    reference = torch.optim.AdamW(references, lr=.01, weight_decay=.1, betas=(.9, .95))
    staging = [torch.empty(2, dtype=torch.float32, pin_memory=True) for _ in range(2)]
    for step in range(3):
        grads = [torch.tensor([.1 * (step + 1), -.2 * (i + 1)], device='cuda') for i in range(3)]
        buckets = [Bucket(0, (Shard(weight, grad, master),))
                   for weight, grad, master in zip(weights, grads, masters, strict=True)]
        for grad, ref in zip(grads, references, strict=True):
            ref.grad = grad.cpu()
        reference.step()
        overlap_bucket_updates(optimizer, buckets, staging)
        for weight, master, ref in zip(weights, masters, references, strict=True):
            torch.testing.assert_close(master, ref)
            torch.testing.assert_close(weight.cpu(), ref.to(torch.bfloat16), rtol=0, atol=0)
            assert master.grad is None
