import copy

import pytest
import torch

from qwen_sft.megatron.fsdp_bounded_optimizer import BucketedCPUShardAdamW
from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW


class Parameter(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_fsdp_grad', None)

    @grad.setter
    def grad(self, value):
        self._fsdp_grad = value


def make(cls, *, progress=None, sizes=(7, 9, 11, 5, 13, 3)):
    params = [Parameter((torch.arange(n, dtype=torch.float32) / 11 + i).bfloat16())
              for i, n in enumerate(sizes)]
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
    assert any(event['phase'] == 'initialize_complete' for event in events)
    assert any(event['phase'] == 'bucket_complete' for event in events)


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
    with pytest.raises(RuntimeError, match='cannot be checkpointed'):
        opt.state_dict()


def test_oversized_shard_is_split_and_matches_fused_adamw():
    params_ref, reference = make(CPUShardAdamW, sizes=(37, 9, 11, 5, 13, 3))
    params, opt = make(BucketedCPUShardAdamW, sizes=(37, 9, 11, 5, 13, 3))
    opt.bucket_bytes = 16 * 4
    for iteration in range(4):
        for i, (a, b) in enumerate(zip(params_ref, params, strict=True)):
            grad = (torch.zeros(a.numel()) if i == 1 else
                    None if i == 2 and iteration % 2 else
                    torch.linspace(-.02, .03, a.numel()) * (iteration + 1))
            a.grad = None if grad is None else grad.clone()
            b.grad = None if grad is None else grad.clone()
        reference.step()
        opt.step()
        assert_equal(reference, opt, params_ref, params)
        assert opt.peak_staging_bytes <= opt.bucket_bytes


def test_large_shard_failure_poison_prevents_reuse_and_checkpoint(monkeypatch):
    params, opt = make(BucketedCPUShardAdamW)
    opt.bucket_bytes = 3 * 4
    assign_clipped(params, 1)
    original = torch.optim._functional.adamw
    calls = []
    def fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('simulated split failure')
        return original(*args, **kwargs)
    monkeypatch.setattr(torch.optim._functional, 'adamw', fail_second)
    with pytest.raises(RuntimeError, match='simulated split failure'):
        opt.step()
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='partial bucket update'):
        opt.step()
    with pytest.raises(RuntimeError, match='cannot be checkpointed'):
        opt.local_checkpoint_state({p: f'p{i}' for i, p in enumerate(params)}, loading=False)
    with pytest.raises(RuntimeError, match='cannot be restored'):
        opt.load_local_checkpoint_state({}, {})


def test_initialize_failure_poison(monkeypatch):
    params, opt = make(BucketedCPUShardAdamW)
    assign_clipped(params, 1)
    def fail(*args, **kwargs):
        raise RuntimeError('simulated init failure')
    monkeypatch.setattr(opt, '_initialize_unchecked', fail)
    with pytest.raises(RuntimeError, match='simulated init failure'):
        opt.step()
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='partial bucket update'):
        opt.initialize()


def test_completion_callback_failure_keeps_optimizer_poisoned():
    def progress(event):
        if event['phase'] == 'bucket_updates_complete':
            raise RuntimeError('completion callback failed')
    params, opt = make(BucketedCPUShardAdamW, progress=progress)
    assign_clipped(params, 1)
    with pytest.raises(RuntimeError, match='completion callback failed'):
        opt.step()
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='cannot be checkpointed'):
        opt.local_checkpoint_state({p: f'p{i}' for i, p in enumerate(params)}, loading=False)


def test_restore_error_poisons_optimizer():
    params, opt = make(BucketedCPUShardAdamW)
    with pytest.raises(ValueError, match='names differ'):
        opt.load_local_checkpoint_state({}, {p: f'p{i}' for i, p in enumerate(params)})
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='partial bucket update'):
        opt.step()


def test_generic_optimizer_restore_is_refused():
    _, opt = make(BucketedCPUShardAdamW)
    with pytest.raises(RuntimeError, match='rank-local checkpoint'):
        opt.load_state_dict({})


def test_unsupported_split_options_fail_before_initialization():
    params, opt = make(BucketedCPUShardAdamW)
    opt.bucket_bytes = 3 * 4
    opt.param_groups[0]['maximize'] = True
    assign_clipped(params, 1)
    before = [p.clone() for p in params]
    with pytest.raises(ValueError, match='ordinary fused AdamW'):
        opt.step()
    assert opt._cpu_optimizer is None and not opt.state
    assert all(torch.equal(p, b) for p, b in zip(params, before, strict=True))
