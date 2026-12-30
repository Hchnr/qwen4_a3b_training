"""Offline split-master research: full state and restart against serial AdamW."""
import copy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from tools.flash_next_split_adamw_reference import SplitAdamWReference
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW


class Parameter(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_fsdp_grad', None)

    @grad.setter
    def grad(self, value):
        self._fsdp_grad = value


def make(device='cpu'):
    values = [Parameter(((torch.arange(n, dtype=torch.float32) - n / 2) / 13 + i / 7)
                        .bfloat16().to(device)) for i, n in enumerate((7, 9, 11, 5, 13, 3))]
    groups = [{'params': values[:3], 'weight_decay': 0.1},
              {'params': values[3:], 'weight_decay': 0.0}]
    options = dict(lr=0.01, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8)
    return values, groups, options


def gradients(params, iteration):
    gs = [None if (i + iteration) % 4 == 0 else
          torch.linspace(-0.08, 0.11, p.numel(), device=p.device) * (i + 1)
          for i, p in enumerate(params)]
    norm = torch.linalg.vector_norm(torch.cat([g.cpu() for g in gs if g is not None]))
    scale = min(1.0, .1 / (float(norm) + 1e-6))
    for p, g in zip(params, gs, strict=True):
        p.grad = None if g is None else g * scale


def assert_matches(ref, opt, ref_params, params):
    full = opt.export_full_state()
    flattened = [x for group in full for x in group]
    for left, right, state in zip(ref_params, params, flattened, strict=True):
        assert torch.equal(left, right)
        for key in ('master_param', 'step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(ref.state[left][key].cpu(), state[key]), key


def test_bucketed_multiple_groups_clipping_skip_and_restore_bitwise():
    p0, g0, options = make()
    p1, g1, _ = make()
    reference = BucketedCPUShardAdamW(g0, bucket_bytes=52, pageable_master=True, **options)
    candidate = SplitAdamWReference(g1, bucket_bytes=52, options=options)
    for iteration in range(5):
        gradients(p0, iteration)
        gradients(p1, iteration)
        reference.step()
        candidate.step()
        assert_matches(reference, candidate, p0, p1)
    saved = candidate.export_full_state()
    p2, g2, _ = make()
    for old, new in zip(p1, p2, strict=True):
        new.data.copy_(old)
    restored = SplitAdamWReference(g2, bucket_bytes=52, options=options)
    restored.load_full_state(copy.deepcopy(saved))
    gradients(p1, 5)
    gradients(p2, 5)
    candidate.step()
    restored.step()
    assert all(torch.equal(a, b) for a, b in zip(p1, p2, strict=True))
    for group_a, group_b in zip(candidate.export_full_state(), restored.export_full_state(), strict=True):
        for a, b in zip(group_a, group_b, strict=True):
            assert all(torch.equal(a[k], b[k]) for k in a)


def test_stale_bits_and_corrupt_checkpoint_fail_closed():
    params, groups, options = make()
    opt = SplitAdamWReference(groups, bucket_bytes=52, options=options)
    before = opt.export_full_state()
    params[0].data.add_(torch.tensor(0.5, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='version mismatch'):
        opt.step()
    assert not opt.poisoned  # preflight failed without any update
    params[0].data.copy_(before[0][0]['master_param'].bfloat16())
    broken = copy.deepcopy(before)
    broken[0][0]['master_param'].add_(0.5)
    with pytest.raises(ValueError, match='model and master'):
        opt.load_full_state(broken)
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='cannot checkpoint'):
        opt.export_full_state()


def test_partial_update_poison_and_nonfinite_rejected(monkeypatch):
    params, groups, options = make()
    opt = SplitAdamWReference(groups, bucket_bytes=52, options=options)
    gradients(params, 0)
    original = torch.optim.AdamW.step
    count = 0
    def fail(self, *args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError('injected bucket failure')
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, 'step', fail)
    with pytest.raises(RuntimeError, match='injected bucket failure'):
        opt.step()
    assert opt.poisoned
    with pytest.raises(RuntimeError, match='partial update'):
        opt.step()
    p, g, options = make()
    p[0].data[0] = float('inf')
    with pytest.raises(ValueError, match='nonfinite'):
        SplitAdamWReference(g, bucket_bytes=52, options=options)


def test_nonfinite_gradient_rejected_before_any_bucket_changes():
    params, groups, options = make()
    opt = SplitAdamWReference(groups, bucket_bytes=52, options=options)
    gradients(params, 0)
    params[-1].grad = torch.full(params[-1].shape, float('nan'))
    before = [p.detach().clone() for p in params]
    with pytest.raises(ValueError, match='nonfinite FP32 gradient'):
        opt.step()
    assert not opt.poisoned
    assert all(torch.equal(a, b) for a, b in zip(params, before, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU required')
def test_cuda_bf16_shards_match_real_bucketed_adamw():
    p0, g0, options = make('cuda')
    p1, g1, _ = make('cuda')
    reference = BucketedCPUShardAdamW(g0, bucket_bytes=52, pageable_master=True, **options)
    candidate = SplitAdamWReference(g1, bucket_bytes=52, options=options)
    for iteration in range(4):
        gradients(p0, iteration)
        gradients(p1, iteration)
        reference.step()
        candidate.step()
        assert_matches(reference, candidate, p0, p1)


def test_fresh_process_resume(tmp_path):
    params, groups, options = make()
    candidate = SplitAdamWReference(groups, bucket_bytes=52, options=options)
    for iteration in range(3):
        gradients(params, iteration)
        candidate.step()
    path = tmp_path / 'checkpoint.pt'
    torch.save({'weights': [p.detach().clone() for p in params],
                'optimizer': candidate.export_full_state()}, path)
    gradients(params, 3)
    candidate.step()
    expected = tmp_path / 'expected.pt'
    torch.save({'weights': [p.detach().clone() for p in params],
                'optimizer': candidate.export_full_state()}, expected)
    script = '''
import sys, torch
from tests.unit.test_flash_next_split_adamw_reference import make, gradients
from tools.flash_next_split_adamw_reference import SplitAdamWReference
data = torch.load(sys.argv[1], weights_only=True)
expected = torch.load(sys.argv[2], weights_only=True)
params, groups, options = make()
for p, w in zip(params, data['weights'], strict=True): p.data.copy_(w)
opt = SplitAdamWReference(groups, bucket_bytes=52, options=options)
opt.load_full_state(data['optimizer'])
gradients(params, 3); opt.step()
assert all(torch.equal(p, w) for p, w in zip(params, expected['weights'], strict=True))
for a, b in zip(opt.export_full_state(), expected['optimizer'], strict=True):
 for x, y in zip(a, b, strict=True):
  assert all(torch.equal(x[k], y[k]) for k in x)
'''
    root = Path(__file__).resolve().parents[2]
    search_path = [str(root), str(root / 'src')]
    if os.environ.get('PYTHONPATH'):
        search_path.append(os.environ['PYTHONPATH'])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(search_path))
    result = subprocess.run([sys.executable, '-c', script, str(path), str(expected)],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_split_bits_round_trip_midpoints_and_reject_corruption():
    from tools.flash_next_split_master_bits import decode, encode

    raw = np.array([0x3f800000, 0x3f808000, 0x3f818000, 0xbf808000, 0x3f80ffff], dtype=np.uint32)
    original = raw.view(np.float32)
    rounded, low, ties, size = encode(original)
    assert np.array_equal(decode(rounded, low, ties, size).view(np.uint32), raw)
    broken = ties.copy()
    broken[0] ^= 1
    with pytest.raises(ValueError, match='tie metadata'):
        decode(rounded, low, broken, size)
    with pytest.raises(ValueError, match='nonfinite'):
        encode(np.array([np.inf], dtype=np.float32))


def test_split_bits_randomized_finite_round_trip():
    from tools.flash_next_split_master_bits import decode, encode

    rng = np.random.default_rng(1229)
    values = rng.uniform(-1.e10, 1.e10, 10000).astype(np.float32)
    rounded, low, ties, size = encode(values)
    restored = decode(rounded, low, ties, size)
    assert np.array_equal(restored.view(np.uint32), values.view(np.uint32))
