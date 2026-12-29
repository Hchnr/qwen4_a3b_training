"""CPU parity for an opt-in native-CE chunking candidate; not a GPU memory test."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce, configured_chunk_rows
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput, flash_next_loss
from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts


class NativeCE:
    config = SimpleNamespace(tensor_model_parallel_size=1)

    @staticmethod
    def compute_language_model_loss(labels, logits):
        return F.cross_entropy(logits.float().permute(1, 2, 0), labels, reduction='none')


@pytest.mark.parametrize('chunk', [1, 3, 8, 13])
def test_every_position_and_logit_gradient_match_native(chunk):
    torch.manual_seed(17)
    labels = torch.randint(0, 23, (1, 8))
    initial = (torch.randn(8, 1, 23) * 6).to(torch.bfloat16)
    weight = torch.tensor([[1., 0., .3, 0., 2., .5, 0., 1.]])
    results = []
    for use_chunk in (False, True):
        logits = initial.clone().requires_grad_(True)
        loss = (chunked_native_ce(NativeCE(), labels, logits, chunk) if use_chunk
                else NativeCE.compute_language_model_loss(labels, logits))
        (loss * weight).sum().backward()
        results.append((loss.detach(), logits.grad))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)


def test_packed_masks_mtp_and_shared_head_gradients_match():
    torch.manual_seed(21)
    labels = torch.randint(0, 19, (1, 8))
    batch = SimpleNamespace(input_ids=torch.arange(8).view(1, 8),
        loss_mask=torch.tensor([[0., 1., 0., 1., 1., 0., 0., 0.]]),
        lengths=SimpleNamespace(physical=5), segment_lengths=(2, 3, 3))
    counts = batch_loss_counts(batch)
    main0 = torch.randn(8, 1, 6).to(torch.bfloat16)
    mtp0 = torch.randn(8, 1, 6).to(torch.bfloat16)
    weight0 = torch.randn(19, 6).to(torch.bfloat16)
    shifted = shift_mtp_inputs(main0[:, 0], labels[0], torch.ones(8), (2, 3, 3), valid_lengths=(2, 3, 0))
    results = []
    for use_chunk in (False, True):
        main = main0.clone().requires_grad_(True)
        mtp = mtp0.clone().requires_grad_(True)
        weight = weight0.clone().requires_grad_(True)
        main_logits, mtp_logits = F.linear(main, weight), F.linear(mtp, weight)
        if use_chunk:
            ce = chunked_native_ce(NativeCE(), labels, main_logits, 3)
            mtp_ce = chunked_native_ce(NativeCE(), shifted.labels.unsqueeze(0), mtp_logits, 3)
        else:
            ce = NativeCE.compute_language_model_loss(labels, main_logits)
            mtp_ce = NativeCE.compute_language_model_loss(shifted.labels.unsqueeze(0), mtp_logits)
        qsa = tuple(torch.tensor(float(i), requires_grad=True) for i in range(13))
        output = FlashNextLossOutput.create(ce, mtp_ce, qsa, counts.qsa)
        total, tokens, _ = flash_next_loss(output, batch=batch, global_counts=counts)
        total.backward()
        results.append((ce.detach(), mtp_ce.detach(), total.detach(), tokens, main.grad, mtp.grad,
                        weight.grad, tuple(x.grad for x in qsa)))
    for a, b in zip(results[0][:-1], results[1][:-1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(results[0][-1], results[1][-1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_forward_saves_no_full_float_softmax():
    labels = torch.randint(0, 31, (1, 9))
    initial = torch.randn(9, 1, 31, dtype=torch.bfloat16)
    saved = []
    for chunk in (None, 3):
        tensors = []
        logits = initial.clone().requires_grad_(True)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: tensors.append((t.dtype, tuple(t.shape))) or t,
                                                       lambda t: t):
            loss = (NativeCE.compute_language_model_loss(labels, logits) if chunk is None
                    else chunked_native_ce(NativeCE(), labels, logits, chunk))
        saved.append(tensors)
        loss.sum().backward()
    assert any(dtype == torch.float32 and torch.tensor(shape).prod() >= initial.numel()
               for dtype, shape in saved[0])
    assert not any(dtype == torch.float32 and torch.tensor(shape).prod() >= initial.numel()
                   for dtype, shape in saved[1])


def test_default_disabled_and_invalid_settings_fail_closed():
    assert configured_chunk_rows({}) is None
    assert configured_chunk_rows({'QWEN_FLASH_CE_CHUNK_TOKENS': '128'}) == 128
    for bad in ('', '0', '-1', '1.5', '1 ', '16385'):
        with pytest.raises(ValueError):
            configured_chunk_rows({'QWEN_FLASH_CE_CHUNK_TOKENS': bad})
    with pytest.raises(ValueError, match='TP1'):
        chunked_native_ce(SimpleNamespace(config=SimpleNamespace(tensor_model_parallel_size=2)),
                          torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1, 3), dtype=torch.bfloat16), 1)


def test_higher_order_gradient_fails_closed():
    logits = torch.randn(4, 1, 5, dtype=torch.bfloat16, requires_grad=True)
    loss = chunked_native_ce(NativeCE(), torch.zeros((1, 4), dtype=torch.int64), logits, 2).sum()
    with pytest.raises(RuntimeError, match='higher-order'):
        torch.autograd.grad(loss, logits, create_graph=True)
