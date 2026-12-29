from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput, flash_next_loss, mtp_supervision_mask
from qwen_sft.megatron.flash_next.update_batch import LossCounts, batch_loss_counts


def sample():
    return SimpleNamespace(input_ids=torch.zeros((1, 10), dtype=torch.long),
                           loss_mask=torch.tensor([[0., 1., 1., 0., 1., 1., 1., 0., 0., 0.]]),
                           lengths=SimpleNamespace(physical=7), segment_lengths=(4, 3, 3))


def test_loss_callback_matches_explicit_three_term_objective():
    b = sample()
    local = batch_loss_counts(b)
    assert mtp_supervision_mask(b).tolist() == [[1, 1, 0, 0, 1, 1, 0, 0, 0, 0]]
    x = torch.tensor(2., requires_grad=True)
    ce = torch.arange(10, dtype=torch.float32)[None, :] * x
    mtp = torch.arange(10, dtype=torch.float32)[None, :] * (x + 1)
    kl = tuple(x * (i + 1) for i in range(13))
    report, auxiliary = [], []
    output = FlashNextLossOutput.create(ce, mtp, kl, local.qsa)
    # Pseudo-global denominators differ from the local number of positions.
    counts = LossCounts(10, 8, (2,) * 12 + (0,))
    numerator, c, metrics = flash_next_loss(output, batch=b, global_counts=counts,
                                           loss_reports=report, auxiliary_reports=auxiliary)
    ce_sum = (ce * b.loss_mask).sum()
    mtp_sum = (mtp * mtp_supervision_mask(b)).sum()
    expected = ce_sum + 0.1 * 10 / 8 * mtp_sum + 0.01 / 13 * 10 / 2 * sum(kl[:12])
    torch.testing.assert_close(numerator, expected)
    torch.testing.assert_close(torch.autograd.grad(numerator, x, retain_graph=True)[0],
                               torch.autograd.grad(expected, x)[0])
    assert c.item() == 5 and metrics['lm loss'].tolist() == [ce_sum.item(), 5]
    assert report[0].tolist() == metrics['lm loss'].tolist() and auxiliary[0]['mtp_tokens'] == 4


def test_rejects_missing_layers_and_count_mismatch():
    b = sample()
    local = batch_loss_counts(b)
    output = FlashNextLossOutput.create(torch.ones_like(b.loss_mask), torch.ones_like(b.loss_mask),
                                 (torch.tensor(0.),) * 13, (0,) * 13)
    with pytest.raises(ValueError, match='QSA loss counts'):
        flash_next_loss(output, batch=b, global_counts=local)


def test_fsdp_top_level_hook_observes_independent_qsa_loss():
    from torch.utils._pytree import tree_map

    leaves = [torch.tensor(float(i), requires_grad=True) for i in range(15)]
    output = FlashNextLossOutput.create(leaves[0] * 2, leaves[1] * 2,
                                        (x * 2 for x in leaves[2:]), (1,) * 13)
    # Mirror the pinned Megatron FSDP post-forward hook, including tree_map.
    viewed = tree_map(lambda t: t.view_as(t) if torch.is_tensor(t) else t, output)
    assert isinstance(viewed, FlashNextLossOutput)
    tensors = [t for t in viewed if isinstance(t, torch.Tensor)]
    assert len(tensors) == 15 and len(viewed.qsa_sums) == 13
    calls = []
    handle = torch.autograd.graph.register_multi_grad_hook(tensors, lambda grad: calls.append(grad), mode='any')
    viewed.qsa_sums[4].backward()
    handle.remove()
    assert calls and leaves[6].grad.item() == 2.0
