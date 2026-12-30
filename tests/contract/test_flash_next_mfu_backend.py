"""Actual pinned QSA core dispatch is observed without predicting sparse fallback."""
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
def test_actual_native_dense_and_ambiguous_sparse_dispatch():
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSACoreAttention, _DENSE_QSA_SELECTION, QSASelection
    from qwen_sft.megatron.flash_next.mfu_runtime import observe_core_backend
    class Dense(nn.Module):
        def __init__(self, **kwargs): super().__init__()
        def forward(self, q, k, v, mask, **kwargs): return q * 2
    config = SimpleNamespace(attention_dropout=0.0, kv_channels=4, qsa_force_sparse=False)
    core = QSACoreAttention(config, 1, None, 'self', dense_core_attention=Dense)
    q = torch.randn(4, 2, 4, requires_grad=True)
    core.set_selection(_DENSE_QSA_SELECTION)
    dense = {}
    with observe_core_backend(dense, core):
        output = core(q, q, q, None)
    assert dense['main_attention_backend'] == 'DENSE_CORE_OBSERVED'
    assert dense['dense_core_calls'] == 1
    torch.testing.assert_close(torch.autograd.grad(output.sum(), q)[0], torch.full_like(q, 2))
    sel = QSASelection(torch.zeros((1, 4), dtype=torch.int32), torch.arange(4)[None, :],
                       torch.zeros(4, dtype=torch.uint8), 1, torch.tensor(1), 4, False)
    core.set_selection(sel)
    core.sparse_backend = 'dense_masked'
    core._dense_masked_forward = lambda q, k, v, selection, is_thd: q * 3
    sparse = {}
    with observe_core_backend(sparse, core):
        result = core(q, q, q, None)
    assert sparse['main_attention_backend'] == 'SPARSE_OR_UNKNOWN'
    assert sparse['dense_core_calls'] == 0
    torch.testing.assert_close(result, q * 3)
    core.sparse_backend = 'flex'
    core._flex_forward = lambda q, k, v, selection, is_thd: core._dense_masked_forward(q, k, v, selection, is_thd)
    fallback = {}
    with observe_core_backend(fallback, core):
        result = core(q, q, q, None)
    assert fallback['main_attention_backend'] == 'SPARSE_OR_UNKNOWN'
    torch.testing.assert_close(result, q * 3)
