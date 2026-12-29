from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from qwen_sft.megatron.flash_next.loss_step import mtp_supervision_mask
from qwen_sft.megatron.flash_next.supervised_heads import describe_selections, prepare_selections, project_masked_losses


class ToyLanguage(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.output_layer = nn.Linear(7, 13, bias=False, dtype=dtype)
        self.calls = []

    def compute_language_model_loss(self, labels, logits):
        return F.cross_entropy(logits[:, 0].float(), labels[0], reduction='none').unsqueeze(0)


def project(model, hidden, weight, gather):
    assert weight is None and gather is None
    model.calls.append(hidden.shape[0])
    return model.output_layer(hidden)


def batch(mask):
    return SimpleNamespace(input_ids=torch.zeros((1, 10), dtype=torch.long),
                           loss_mask=torch.tensor([mask], dtype=torch.float32),
                           lengths=SimpleNamespace(physical=8), segment_lengths=(3, 5, 2))


@pytest.mark.parametrize('mask,slots', [
    ([0, 1, 1, 0, 1, 1, 0, 1, 0, 0], 6),  # both sparse, different MTP mask
    ([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4),  # empty MTP, dummy-only head
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4),  # no local CE or MTP
    ([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], 6),  # main overflow, MTP fits
    ([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], 4),  # both overflow
])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_sparse_and_dense_masked_loss_and_gradients(mask, slots, dtype):
    torch.manual_seed(12)
    sample = batch(mask)
    mtp_mask = mtp_supervision_mask(sample).bool()
    main_mask = sample.loss_mask.bool()
    labels = torch.randint(0, 13, (1, 10))
    mtp_labels = torch.randint(0, 13, (1, 10))
    initial = ToyLanguage(dtype)
    baseline, sparse = ToyLanguage(dtype), ToyLanguage(dtype)
    baseline.load_state_dict(initial.state_dict())
    sparse.load_state_dict(initial.state_dict())
    base_hidden = [torch.randn(10, 1, 7, dtype=dtype, requires_grad=True) for _ in range(2)]
    sparse_hidden = [x.detach().clone().requires_grad_() for x in base_hidden]
    selection = prepare_selections(sample, slots, device='cpu')
    description = describe_selections(sample, slots, selection)
    assert description['main']['supervised_rows'] == int(main_mask.sum())
    assert description['mtp']['supervised_rows'] == int(mtp_mask.sum())
    for name, dense_rows in [('main', 8), ('mtp', 6)]:
        assert description[name]['mode'] == ('dense_fallback' if selection[name] is None else 'fixed_slots')
        assert description[name]['projected_rows'] == (10 if selection[name] is None else slots)
        assert description[name]['useful_rows'] == (dense_rows if selection[name] is None else selection[name].count)
    dense_outputs = [project_masked_losses(baseline, h, target, None, project_logits=project)
                     for h, target in zip(base_hidden, (labels, mtp_labels), strict=True)]
    sparse_outputs = [project_masked_losses(sparse, h, target, choice, project_logits=project)
                      for h, target, choice in zip(sparse_hidden, (labels, mtp_labels),
                                                   (selection['main'], selection['mtp']), strict=True)]
    # Both terms use fixed global denominators; some rank-local masks may be empty.
    dense_loss = dense_outputs[0].masked_fill(~main_mask, 0).sum() / 17 + dense_outputs[1].masked_fill(~mtp_mask, 0).sum() / 19
    sparse_loss = sparse_outputs[0].masked_fill(~main_mask, 0).sum() / 17 + sparse_outputs[1].masked_fill(~mtp_mask, 0).sum() / 19
    dense_loss.backward()
    sparse_loss.backward()
    atol = 1e-6 if dtype == torch.float32 else 5e-3
    rtol = 1e-6 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(sparse_loss, dense_loss, rtol=rtol, atol=atol)
    for got, expected in zip(sparse_hidden, base_hidden, strict=True):
        torch.testing.assert_close(got.grad, expected.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(sparse.output_layer.weight.grad, baseline.output_layer.weight.grad, rtol=rtol, atol=atol)
    assert baseline.calls == [10, 10]
    assert sparse.calls == [10 if selection[name] is None else slots for name in ('main', 'mtp')]
    assert sparse.output_layer.weight.grad is not None


def test_reject_invalid_head_slots_and_padding_mask():
    sample = batch([0] * 10)
    for slots in (0, -1, True, 11):
        with pytest.raises(ValueError):
            prepare_selections(sample, slots, device='cpu')
    with pytest.raises(ValueError, match='padding'):
        prepare_selections(batch([0] * 9 + [1]), 4, device='cpu')
