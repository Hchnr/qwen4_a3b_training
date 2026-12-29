from contextlib import contextmanager

import pytest
import torch

from qwen_sft.megatron.flash_next.adamw_nvtx import AdamWAnnotations
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW


class Parameter(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_fsdp_grad', None)

    @grad.setter
    def grad(self, value):
        self._fsdp_grad = value


def make():
    params = [Parameter(torch.arange(n, dtype=torch.float32).bfloat16()) for n in (5, 7, 3)]
    optimizer = BucketedCPUShardAdamW([{'params': params}], lr=0.01, weight_decay=.1,
                                    betas=(.9, .95), eps=1e-8, bucket_bytes=7*4,
                                    pageable_master=True)
    return params, optimizer


def test_serial_scopes_do_not_change_updates_or_staging():
    labels = []

    @contextmanager
    def scope(label):
        labels.append(('begin', label))
        try:
            yield
        finally:
            labels.append(('end', label))

    ref_params, ref = make()
    test_params, test = make()
    test._nvtx = AdamWAnnotations(environ={'QWEN_FLASH_ADAMW_NVTX': '1',
                                           'QWEN_FLASH_ADAMW_NVTX_RANK': '0', 'RANK': '0'},
                                  factory=scope)
    for step in range(3):
        for left, right in zip(ref_params, test_params, strict=True):
            grad = torch.linspace(-.2, .3, left.numel(), dtype=torch.float32) * (step + 1)
            left.grad, right.grad = grad.clone(), grad.clone()
        ref.step(); test.step()
        for left, right in zip(ref_params, test_params, strict=True):
            assert torch.equal(left, right)
            for key in ('master_param', 'step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(ref.state[left][key], test.state[right][key]), key
    assert ref.peak_staging_bytes == test.peak_staging_bytes <= 7*4
    begins = [label for typ, label in labels if typ == 'begin']
    assert len(begins) == 3*3*5
    for name in ('d2h_enqueue', 'd2h_wait', 'cpu_adam', 'h2d_enqueue', 'h2d_wait'):
        assert sum(label.startswith('flash.adamw.' + name + ' ') for label in begins) == 9
    assert [label for typ, label in labels if typ == 'end'] == begins


def test_nvtx_scope_closes_and_partial_update_is_poisoned(monkeypatch):
    labels = []

    @contextmanager
    def scope(label):
        labels.append(('begin', label))
        try:
            yield
        finally:
            labels.append(('end', label))

    params, opt = make()
    for p in params:
        p.grad = torch.ones(p.shape, dtype=torch.float32)
    opt.initialize()
    opt._nvtx = AdamWAnnotations(environ={'QWEN_FLASH_ADAMW_NVTX': '1',
                                          'QWEN_FLASH_ADAMW_NVTX_RANK': '0', 'RANK': '0'},
                                 factory=scope)
    def fail():
        raise RuntimeError('test update failure')
    monkeypatch.setattr(opt._cpu_optimizer, 'step', fail)
    with pytest.raises(RuntimeError, match='test update failure'):
        opt.step()
    assert opt.poisoned
    assert labels[-2][0] == 'begin' and labels[-1] == ('end', labels[-2][1])
    assert labels[-2][1].startswith('flash.adamw.cpu_adam ')
