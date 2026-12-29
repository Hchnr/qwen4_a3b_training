from contextlib import contextmanager

import pytest
import torch
from torch import nn

from qwen_sft.megatron.flash_next.moe_nvtx import _METHODS, install_moe_nvtx


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def route(self, x, *, fail=False):
        if fail:
            raise RuntimeError('injected')
        return x * self.weight

    def preprocess(self, x): return x + 1
    def dispatch(self, x): return x * 2
    def routed_experts_compute(self, x): return x.square()
    def shared_experts_compute(self, x): return x - 1
    def combine(self, x): return x / 2
    def postprocess(self, x): return x + 3

    def forward(self, x):
        for name in _METHODS:
            x = getattr(self, name)(x)
        return x


def test_markers_keep_values_gradients_and_exception_unwind():
    plain = nn.Sequential(MoE(), MoE())
    measured = nn.Sequential(MoE(), MoE())
    events = []
    @contextmanager
    def scope(name):
        events.append(('enter', name))
        try:
            yield
        finally:
            events.append(('exit', name))
    assert install_moe_nvtx([measured], expected_layers=2, layer_type=MoE, range_factory=scope) == [measured]
    x1 = torch.tensor(0.75, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_()
    y1, y2 = plain(x1), measured(x2)
    y1.backward(); y2.backward()
    torch.testing.assert_close(y1, y2)
    torch.testing.assert_close(x1.grad, x2.grad)
    for a, b in zip(plain.parameters(), measured.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)
    assert len(events) == 2 * len(_METHODS) * 2
    assert events[:2] == [('enter', 'flash_moe/0/route'), ('exit', 'flash_moe/0/route')]
    with pytest.raises(RuntimeError, match='injected'):
        measured[0].route(x2, fail=True)
    assert events[-2:] == [('enter', 'flash_moe/0/route'), ('exit', 'flash_moe/0/route')]
    with pytest.raises(ValueError, match='already instrumented'):
        install_moe_nvtx([measured], expected_layers=2, layer_type=MoE, range_factory=scope)


def test_wrong_layer_count_fails_before_modification():
    model = nn.Sequential(MoE())
    with pytest.raises(ValueError, match='expected 2'):
        install_moe_nvtx([model], expected_layers=2, layer_type=MoE, range_factory=lambda _: None)
    assert not hasattr(model[0], '_flash_moe_nvtx')
