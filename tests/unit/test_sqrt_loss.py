import math
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from qwen_sft.megatron.masked_head import masked_head_loss
from qwen_sft.megatron.sqrt_loss import report_sqrt_loss, sqrt_gradient_normalization, sqrt_token_weights
from qwen_sft.megatron.step import action_vl_forward_step


def test_sqrt_token_weights_count_only_valid_targets_in_each_packed_sample():
    lengths = (104, 404, 1604, 4)
    mask = torch.zeros(1, sum(lengths))
    for sample, n in zip(mask.split(lengths, dim=1), (100, 400, 1600, 0), strict=True):
        sample[:, 1:1 + n] = 1
    original = mask.clone()
    weights = sqrt_token_weights(mask, lengths)
    torch.testing.assert_close(original, mask)
    torch.testing.assert_close(weights[~mask.bool()], torch.zeros_like(weights[~mask.bool()]))
    totals = torch.stack([segment.sum() for segment in weights.split(lengths, dim=1)])
    torch.testing.assert_close(totals, torch.tensor([10., 20., 40., 0.]))
    with pytest.raises(ValueError, match="binary"):
        sqrt_token_weights(mask * 2, lengths)
    with pytest.raises(ValueError, match="boundaries"):
        sqrt_token_weights(mask, lengths[:-1])


@pytest.fixture
def native(monkeypatch):
    def masked_next_token_loss(mask, rows):
        numerator = (mask * rows).sum()
        count = mask.sum().int()
        return numerator, count, {"lm loss": torch.stack((numerator.detach(), count))}

    training = SimpleNamespace(finalize_model_grads=lambda model, count, **kw: count)
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(training=training))
    monkeypatch.setitem(sys.modules, "megatron.training.forward_steps.llm_step",
                        SimpleNamespace(masked_next_token_loss=masked_next_token_loss))
    monkeypatch.setitem(sys.modules, "qwen_sft.megatron.packing",
                        SimpleNamespace(action58_packed_seq_params=lambda *a, **kw: SimpleNamespace()))
    transformer = SimpleNamespace(calculate_per_token_loss=True, finalize_model_grads_func=None)
    return training, transformer


@pytest.mark.parametrize("masked_head", [True, False])
def test_sqrt_gradients_and_metrics_across_uneven_ranks_and_microbatches(native, masked_head):
    training, transformer = native
    generator = torch.Generator().manual_seed(42)
    h = torch.randn(12, 3, generator=generator, requires_grad=True)
    w = torch.randn(7, 3, generator=generator, requires_grad=True)
    labels = torch.randint(7, (1, 12), generator=generator)
    lengths = (4, 4, 4)

    class Model:
        def parameters(self):
            return iter((h, w))

        def __call__(self, *, packed_seq_params, **kwargs):
            if masked_head:
                mask = packed_seq_params.action58_head_loss_mask
                rows, scalar = masked_head_loss(h, w, labels.flatten(), mask.flatten(), 3)
                return rows.view_as(labels), scalar
            return F.cross_entropy(h @ w.T, labels.flatten(), reduction="none").view_as(labels)

    reference_rows = F.cross_entropy(h @ w.T, labels.flatten(), reduction="none")
    reference = []
    denominators = []
    reports = []
    # Two simulated ranks, two microbatches each. Include a zero-count batch,
    # padding-only segments and several separated assistant spans per sample.
    for masks in (("101011110000", "000000000000"), ("100010110000", "110000100000")):
        with sqrt_gradient_normalization(transformer):
            total_count = torch.zeros([], dtype=torch.int32)
            for bits in masks:
                binary = torch.tensor([[float(x) for x in bits]])
                batch = SimpleNamespace(
                    input_ids=labels, labels=labels, loss_mask=binary, segment_lengths=lengths,
                    position_ids=None, image_grid_thw=torch.empty(0), pixel_values=torch.empty(0),
                )
                raw = []
                output, loss = action_vl_forward_step(
                    iter([batch]), Model(), loss_reports=raw, masked_head=masked_head,
                    loss_weighting="sqrt", weighted_loss_reports=reports,
                )
                numerator, count, metrics = loss(output)
                numerator.backward()
                total_count += count
                assert count.item() == bits.count("1")
                assert metrics["lm loss"] is reports[-1] and not reports[-1].requires_grad
                torch.testing.assert_close(raw[0][0], (reference_rows * binary).sum())
                torch.testing.assert_close(raw[0][1], binary.sum())
                for rows, mask in zip(reference_rows.split(lengths), binary.flatten().bool().split(lengths), strict=True):
                    if mask.any():
                        reference.append((rows[mask].mean(), math.sqrt(mask.sum().item())))
            denominators.append(training.finalize_model_grads(None, total_count, pg_collection=None))
    expected_sum = sum(loss * weight for loss, weight in reference)
    expected_weight = sum(weight for _, weight in reference)
    full_denominator = sum(denominators)
    assert full_denominator.item() == pytest.approx(expected_weight)
    metrics = torch.stack(reports).sum(0)
    torch.testing.assert_close(metrics[0], expected_sum)
    torch.testing.assert_close(metrics[1], full_denominator)
    expected_grads = torch.autograd.grad(expected_sum / expected_weight, (h, w))
    for param, expected in zip((h, w), expected_grads, strict=True):
        torch.testing.assert_close(param.grad / full_denominator, expected)


def test_finalizer_clears_weights_and_fails_closed(native):
    training, transformer = native
    original = training.finalize_model_grads
    with sqrt_gradient_normalization(transformer):
        for n in (2, 5):
            weights = sqrt_token_weights(torch.ones(1, n), (n,))
            report_sqrt_loss(weights.sum(), weights, None)
            assert training.finalize_model_grads(None, torch.tensor(n)).item() == pytest.approx(math.sqrt(n))
        with pytest.raises(RuntimeError, match="Missing"):
            training.finalize_model_grads(None, torch.tensor(0))
    assert training.finalize_model_grads is original
    with pytest.raises(RuntimeError, match="requires"):
        report_sqrt_loss(torch.tensor(0.), torch.tensor([0.]), None)
