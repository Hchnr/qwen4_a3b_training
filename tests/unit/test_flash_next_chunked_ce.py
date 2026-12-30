"""Contracts for the opt-in bounded-temporary dual-head CE path."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce, configured_chunk_rows


def _native(labels, logits):
    seq, batch, vocab = logits.shape
    losses = F.cross_entropy(logits.float().reshape(seq * batch, vocab),
                             labels.transpose(0, 1).reshape(-1), reduction='none')
    return losses.reshape(seq, batch).transpose(0, 1)


@pytest.mark.parametrize('chunk', [1, 4, 32])
def test_two_heads_match_native_loss_and_bf16_gradients(chunk):
    generator = torch.Generator().manual_seed(2026)
    initial = [torch.randn(11, 2, 29, generator=generator).bfloat16() for _ in range(2)]
    labels = [torch.randint(0, 29, (2, 11), generator=generator) for _ in range(2)]
    # Different masks and weights simulate independent CE and shifted MTP heads.
    weights = [torch.randn(11, 2, generator=generator).transpose(0, 1) for _ in range(2)]
    weights[0][0, ::3] = 0
    weights[1][1, 1::2] = 0
    language = SimpleNamespace(config=SimpleNamespace(tensor_model_parallel_size=1),
                               compute_language_model_loss=_native)
    def run(use_chunk):
        logits = [x.clone().requires_grad_() for x in initial]
        losses = [(chunked_native_ce(language, target, value, chunk) if use_chunk else _native(target, value))
                  for target, value in zip(labels, logits, strict=True)]
        total = sum((loss * weight).sum() for loss, weight in zip(losses, weights, strict=True))
        gradients = torch.autograd.grad(total, logits)
        return losses, gradients
    baseline, bgrad = run(False)
    candidate, cgrad = run(True)
    for a, b in zip(baseline, candidate, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(bgrad, cgrad, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_disabled_by_default_and_rejects_invalid_settings():
    assert configured_chunk_rows({}) is None
    assert configured_chunk_rows({'QWEN_FLASH_CE_CHUNK_TOKENS': '64'}) == 64
    for value in ('0', '-1', '1.5', '', '16385', '６４'):
        with pytest.raises(ValueError):
            configured_chunk_rows({'QWEN_FLASH_CE_CHUNK_TOKENS': value})
    logits = torch.randn(2, 1, 3, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.zeros((1, 2), dtype=torch.long)
    language = SimpleNamespace(config=SimpleNamespace(tensor_model_parallel_size=2),
                               compute_language_model_loss=_native)
    with pytest.raises(ValueError, match='TP1'):
        chunked_native_ce(language, labels, logits, 1)


def test_forward_retains_no_full_fp32_softmax():
    logits = torch.randn(9, 1, 31, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.zeros((1, 9), dtype=torch.long)
    language = SimpleNamespace(config=SimpleNamespace(tensor_model_parallel_size=1),
                               compute_language_model_loss=_native)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: (saved.append(tensor) or tensor), lambda tensor: tensor):
        result = chunked_native_ce(language, labels, logits, 3)
    assert len(saved) == 2 and all(t.dtype != torch.float32 for t in saved)
    assert any(t.data_ptr() == logits.data_ptr() for t in saved)
    result.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
