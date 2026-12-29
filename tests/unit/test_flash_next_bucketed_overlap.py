"""CPU simulation of the diagnostic optimizer wiring, not a CUDA test."""
import pytest
import torch

from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW


class Parameter(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_fsdp_grad', None)

    @grad.setter
    def grad(self, value):
        self._fsdp_grad = value


class CPUFakeRuntime:
    fail_second_d2h = False

    def __init__(self, device):
        self.count = 0

    def copy_to_cpu(self, bucket, staging):
        self.count += 1
        if self.fail_second_d2h and self.count == 2:
            raise RuntimeError('simulated second d2h failure')
        offset = 0
        for shard in bucket.shards:
            n = shard.grad.numel()
            staging[offset:offset + n].view_as(shard.grad).copy_(shard.grad)
            offset += n
        return self.count

    def wait_copy_to_cpu(self, event):
        pass

    def copy_to_device(self, bucket):
        for shard in bucket.shards:
            shard.weight.copy_(shard.master)

    def finish(self):
        pass


@pytest.fixture
def fake_cuda(monkeypatch):
    import qwen_sft.megatron.flash_next.cpu_adamw_overlap as overlap
    original_empty_like = torch.empty_like

    def empty_like(*args, **kwargs):
        if kwargs.get('pin_memory'):
            kwargs['pin_memory'] = False
        return original_empty_like(*args, **kwargs)

    monkeypatch.setattr(torch, 'empty_like', empty_like)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(overlap, '_validate', lambda *args: torch.device('cpu'))
    monkeypatch.setattr(overlap, '_CudaRuntime', CPUFakeRuntime)


def make(overlap):
    parameters = [Parameter((torch.arange(n).float() / 10 + i).bfloat16())
                  for i, n in enumerate((7, 9, 11, 5, 13, 3))]
    groups = [{'params': parameters[:3], 'weight_decay': .1},
              {'params': parameters[3:], 'weight_decay': 0.}]
    optimizer = BucketedCPUShardAdamW(groups, lr=.001, weight_decay=.1,
                                     betas=(.9, .95), eps=1e-8, bucket_bytes=13 * 4,
                                     overlap_transfers=overlap)
    return parameters, optimizer


def test_wired_overlap_matches_baseline_across_steps_and_reuses_buffers(fake_cuda):
    reference_params, reference = make(False)
    overlap_params, candidate = make(True)
    for step in range(4):
        for i, (p, q) in enumerate(zip(reference_params, overlap_params, strict=True)):
            gradient = None if (i + step) % 4 == 0 else torch.arange(p.numel()).float() / 100
            p.grad = gradient
            q.grad = None if gradient is None else gradient.clone()
        reference.step()
        candidate.step()
        if step == 0:
            buffers = candidate._staging, candidate._staging2
        assert candidate._staging is buffers[0] and candidate._staging2 is buffers[1]
        for p, q in zip(reference_params, overlap_params, strict=True):
            assert torch.equal(p, q)
            for key in ('master_param', 'step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(reference.state[p][key], candidate.state[q][key])
        assert not candidate.poisoned
    assert candidate.peak_staging_bytes == 2 * 13 * 4
    assert candidate.allocated_bytes['grad_staging'] == candidate.peak_staging_bytes


@pytest.mark.parametrize('overlap', [False, True])
def test_nvtx_scopes_preserve_wired_optimizer_updates(fake_cuda, overlap):
    from contextlib import contextmanager
    from qwen_sft.megatron.flash_next.adamw_nvtx import AdamWAnnotations

    ref_params, reference = make(overlap)
    params, candidate = make(overlap)
    labels = []

    @contextmanager
    def scope(label):
        labels.append(label)
        yield

    candidate._nvtx = AdamWAnnotations(environ={'QWEN_FLASH_ADAMW_NVTX': '1',
        'QWEN_FLASH_ADAMW_NVTX_RANK': '15', 'RANK': '15'}, factory=scope)
    for i, (p, q) in enumerate(zip(ref_params, params, strict=True)):
        p.grad = torch.arange(p.numel()).float() / (i + 1)
        q.grad = p.grad.clone()
    reference.step()
    candidate.step()
    for p, q in zip(ref_params, params, strict=True):
        assert torch.equal(p, q)
        for key in ('master_param', 'step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(reference.state[p][key], candidate.state[q][key])
    for phase in ('d2h_enqueue', 'd2h_wait', 'cpu_adam', 'h2d_enqueue'):
        assert any('flash.adamw.' + phase in label for label in labels)
    if overlap:
        assert 'flash.adamw.transfer_streams_final_drain' in labels
    else:
        assert any('flash.adamw.h2d_wait' in label for label in labels)


def test_wired_failure_poisons_and_blocks_checkpoint(fake_cuda, monkeypatch):
    params, optimizer = make(True)
    for parameter in params:
        parameter.grad = torch.ones(parameter.shape, dtype=torch.float32)
    monkeypatch.setattr(CPUFakeRuntime, 'fail_second_d2h', True)
    with pytest.raises(RuntimeError, match='simulated second d2h failure'):
        optimizer.step()
    assert optimizer.poisoned
    with pytest.raises(RuntimeError, match='partial bucket update'):
        optimizer.step()
    with pytest.raises(RuntimeError, match='cannot be checkpointed'):
        optimizer.state_dict()


def test_pageable_master_overlap_is_rejected():
    with pytest.raises(ValueError, match='pinned master'):
        BucketedCPUShardAdamW([Parameter(torch.ones(2, dtype=torch.bfloat16))],
                            lr=.001, weight_decay=.1, betas=(.9, .95), eps=1e-8,
                            pageable_master=True, overlap_transfers=True)
