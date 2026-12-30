import copy

import pytest
import torch

from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW


class Parameter(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_fsdp_grad', None)

    @grad.setter
    def grad(self, value):
        self._fsdp_grad = value


def make(cls, *, progress=None):
    params = [Parameter((torch.arange(n, dtype=torch.float32) / 11 + i).bfloat16())
              for i, n in enumerate((7, 9, 11, 5, 13, 3))]
    groups = [{'params': params[:3], 'weight_decay': .1}, {'params': params[3:], 'weight_decay': 0.}]
    options = dict(lr=.01, weight_decay=.1, betas=(.9, .95), eps=1e-8)
    if cls is BucketedCPUShardAdamW:
        options.update(bucket_bytes=13 * 4, pageable_master=True, progress=progress, progress_bytes=4)
    return params, cls(groups, **options)


def assign_clipped(params, iteration):
    gradients = [None if (i + iteration) % 4 == 0 else torch.linspace(.01, .08, p.numel()) * (i + 1)
                 for i, p in enumerate(params)]
    norm = torch.linalg.vector_norm(torch.cat([g for g in gradients if g is not None]))
    scale = min(1., .1 / (float(norm) + 1e-6))
    for parameter, gradient in zip(params, gradients, strict=True):
        parameter.grad = None if gradient is None else gradient * scale
    return float(norm)


def assert_equal(reference, opt, params_ref, params_opt):
    for a, b in zip(params_ref, params_opt, strict=True):
        assert torch.equal(a, b)
        for key in ('master_param', 'step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(reference.state[a][key], opt.state[b][key]), key


def test_multiple_buckets_clip_skip_and_resume_match_baseline_bitwise():
    events = []
    params_ref, reference = make(CPUShardAdamW)
    params, opt = make(BucketedCPUShardAdamW, progress=events.append)
    for iteration in range(3):
        assert assign_clipped(params_ref, iteration) == assign_clipped(params, iteration)
        reference.step(); opt.step()
        assert_equal(reference, opt, params_ref, params)
    # A global non-finite/skip decision happens before either inner optimizer.
    snapshot = [p.clone() for p in params]
    for p in params: p.grad = torch.full_like(p, float('nan'), dtype=torch.float32)
    assert not all(bool(torch.isfinite(p.grad).all()) for p in params)
    assert all(torch.equal(p, old) for p, old in zip(params, snapshot, strict=True))
    names = {p: f'p{i}' for i, p in enumerate(params)}
    states = copy.deepcopy(opt.local_checkpoint_state(names, loading=False))
    restored_params, restored = make(BucketedCPUShardAdamW)
    for old, new in zip(params, restored_params, strict=True): new.data.copy_(old)
    restored.load_local_checkpoint_state(states, {p: f'p{i}' for i, p in enumerate(restored_params)})
    assign_clipped(params, 4); assign_clipped(restored_params, 4)
    opt.step(); restored.step()
    assert_equal(opt, restored, params, restored_params)
    assert opt.peak_staging_bytes <= 13 * 4
    assert opt._staging is not None and opt._staging.numel() * 4 <= opt.bucket_bytes
    assert any(event['phase'] == 'initialize_complete' for event in events)
    assert any(event['phase'] == 'staging_allocated' for event in events)


def test_partial_failure_poison_blocks_further_steps_and_checkpoint(monkeypatch):
    params, opt = make(BucketedCPUShardAdamW)
    assign_clipped(params, 1)
    opt.initialize()
    original = opt._cpu_optimizer.step
    calls = []
    def fail_second():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('simulated bucket failure')
        return original()
    monkeypatch.setattr(opt._cpu_optimizer, 'step', fail_second)
    with pytest.raises(RuntimeError, match='simulated bucket failure'):
        opt.step()
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='partial bucket update'):
        opt.step()
    with pytest.raises(RuntimeError, match='cannot be checkpointed'):
        opt.local_checkpoint_state({p: f'p{i}' for i, p in enumerate(params)}, loading=False)


def test_oversized_shard_fails_before_updates():
    params, opt = make(BucketedCPUShardAdamW)
    opt.bucket_bytes = 8
    assign_clipped(params, 1)
    original = [p.clone() for p in params]
    with pytest.raises(ValueError, match='exceeds the staging limit'):
        opt.step()
    assert all(torch.equal(p, before) for p, before in zip(params, original, strict=True))
    assert not opt.state and opt._cpu_optimizer is None


def test_zero_gradient_applies_adamw_decay_and_reuses_fixed_staging():
    params_ref, reference = make(CPUShardAdamW)
    params, opt = make(BucketedCPUShardAdamW)
    for left, right in zip(params_ref, params, strict=True):
        left.grad = right.grad = None
    params_ref[0].grad = torch.zeros_like(params_ref[0], dtype=torch.float32)
    params[0].grad = torch.zeros_like(params[0], dtype=torch.float32)
    reference.step(); opt.step()
    assert_equal(reference, opt, params_ref, params)
    assert opt.state[params[0]]['step'].item() == 1
    assert opt.state[params[0]]['master_param'][1].item() != params[0][1].float().item()
    staging = opt._staging
    reference.step(); opt.step()
    assert opt._staging is staging
    assert_equal(reference, opt, params_ref, params)


def test_progress_failure_after_updates_poisons_and_blocks_checkpoint():
    def record(event):
        if event['phase'] == 'local_bucket_updates_complete':
            raise OSError('progress disk error')
    params, opt = make(BucketedCPUShardAdamW, progress=record)
    assign_clipped(params, 1)
    with pytest.raises(OSError, match='progress disk error'):
        opt.step()
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='cannot be checkpointed'):
        opt.state_dict()


def test_partial_checkpoint_load_poisons_instance():
    params, opt = make(BucketedCPUShardAdamW)
    names = {p: f'p{i}' for i, p in enumerate(params)}
    states = copy.deepcopy(opt.local_checkpoint_state(names, loading=False))
    states['p0']['master_param'].add_(1.)
    states['p1']['master_param'] = torch.zeros(1)
    with pytest.raises(ValueError, match='shard layout'):
        opt.load_local_checkpoint_state(states, names)
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='cannot be checkpointed'):
        opt.local_checkpoint_state(names, loading=False)
