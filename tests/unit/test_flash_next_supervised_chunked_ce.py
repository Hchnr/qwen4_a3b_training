"""CPU-only parity for the opt-in composed heads and chunked native CE."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput, flash_next_loss, mtp_supervision_mask
from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs
from qwen_sft.megatron.flash_next.supervised_heads import prepare_selections, project_masked_losses
from qwen_sft.megatron.flash_next.update_batch import LossCounts, batch_loss_counts


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(tensor_model_parallel_size=1)
        self.head = nn.Linear(7, 13, bias=False, dtype=torch.bfloat16)
        self.calls = []
        self.ce_rows = []

    def compute_language_model_loss(self, labels, logits):
        self.ce_rows.append(logits.shape[0])
        return F.cross_entropy(logits.float().permute(1, 2, 0), labels, reduction='none')


def project(language, hidden, weight, gather):
    assert weight is None and gather is None
    language.calls.append(hidden.shape[0])
    return language.head(hidden)


@pytest.mark.parametrize('mask,slots', [
    ([0, 1, 1, 0, 1, 1, 0, 1, 0, 0], 6),
    ([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4),
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4),
    ([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], 6),
    ([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], 4),
])
def test_composed_head_matches_dense_loss_and_first_order_gradients(mask, slots):
    torch.manual_seed(12)
    batch = SimpleNamespace(input_ids=torch.zeros((1, 10), dtype=torch.long),
                            loss_mask=torch.tensor([mask], dtype=torch.float32),
                            lengths=SimpleNamespace(physical=8), segment_lengths=(3, 5, 2))
    main_mask = batch.loss_mask.bool()
    mtp_mask = mtp_supervision_mask(batch).bool()
    # No MTP target may cross either packed document boundary or padding.
    assert not mtp_mask[0, [2, 7, 8, 9]].any()
    labels = torch.randint(0, 13, (1, 10))
    hidden0 = [torch.randn(10, 1, 7, dtype=torch.bfloat16) for _ in range(2)]
    shifted = shift_mtp_inputs(hidden0[0][:, 0], labels[0], batch.loss_mask[0],
                               (3, 5, 2), valid_lengths=(3, 5, 0))
    targets = (labels, shifted.labels.unsqueeze(0))
    selections = prepare_selections(batch, slots, device='cpu')
    local = batch_loss_counts(batch)
    global_counts = LossCounts(local.ce + 11, local.mtp + 13, tuple(n + 17 for n in local.qsa))
    weight0 = torch.randn(13, 7, dtype=torch.bfloat16)
    results = []
    for compact in (False, True):
        language = Language()
        with torch.no_grad():
            language.head.weight.copy_(weight0)
        hidden = [h.clone().requires_grad_() for h in hidden0]
        compute = (lambda target, logits: chunked_native_ce(language, target, logits, 3)) if compact else None
        outputs = [project_masked_losses(language, x, target, selections[name] if compact else None,
                                        project_logits=project, compute_loss=compute)
                   for x, target, name in zip(hidden, targets, ('main', 'mtp'), strict=True)]
        # Distinct, non-unit upstream gradients exercise masked scattering and CE backward.
        row_weights = torch.linspace(.4, 1.6, 10).unsqueeze(0)
        qsa = tuple(torch.tensor(float(i + 1), requires_grad=True) for i in range(13))
        output = FlashNextLossOutput.create(outputs[0] * row_weights, outputs[1] * row_weights.flip(1),
                                            qsa, local.qsa)
        total, _, _ = flash_next_loss(output, batch=batch, global_counts=global_counts,
                                      mtp_weight=.37, qsa_weight=.08)
        total.backward()
        results.append((outputs, total.detach(), [x.grad for x in hidden], language.head.weight.grad,
                        [x.grad for x in qsa], language.calls, language.ce_rows))
    dense, composed = results
    for got, expected, mask_ in zip(composed[0], dense[0], (main_mask, mtp_mask), strict=True):
        torch.testing.assert_close(got[mask_], expected[mask_], rtol=0, atol=0)
    torch.testing.assert_close(composed[1], dense[1], rtol=1e-6, atol=1e-6)
    for got, expected in zip(composed[2], dense[2], strict=True):
        torch.testing.assert_close(got, expected, rtol=.02, atol=.005)
    torch.testing.assert_close(composed[3], dense[3], rtol=.02, atol=.005)
    for got, expected in zip(composed[4], dense[4], strict=True):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert composed[5] == [10 if selections[name] is None else slots for name in ('main', 'mtp')]
    # Both heads, including dense fallback, evaluated CE in bounded chunks.
    assert composed[6] and max(composed[6]) <= 3
