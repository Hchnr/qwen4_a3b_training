import pytest
import torch

from qwen_sft.megatron.flash_next.objective import mixed_loss_numerator


def test_global_normalization_and_gradient_with_unequal_rank_counts():
    # Two ranks have different CE counts, matching the hand-worked plan example.
    x = torch.tensor(1.0, requires_grad=True)
    rank0 = mixed_loss_numerator(2*x, 3*x, [1*x]*13, ce_tokens=4, mtp_tokens=2, kl_tokens=[6]*13)
    rank1 = mixed_loss_numerator(12*x, 5*x, [2*x]*13, ce_tokens=4, mtp_tokens=2, kl_tokens=[6]*13)
    total = (rank0 + rank1) / 4
    total.backward()
    assert total.item() == pytest.approx(3.905)
    assert x.grad.item() == pytest.approx(3.905)


def test_zero_global_auxiliary_counts_stay_connected_without_division():
    ce, mtp, kl = (torch.tensor(1., requires_grad=True) for _ in range(3))
    result = mixed_loss_numerator(ce, mtp, [kl], ce_tokens=1, mtp_tokens=0, kl_tokens=[0])
    result.backward()
    assert (ce.grad.item(), mtp.grad.item(), kl.grad.item()) == (1., 0., 0.)


@pytest.mark.parametrize('kwargs', [
    dict(ce_tokens=0, mtp_tokens=1, kl_tokens=[1]),
    dict(ce_tokens=1, mtp_tokens=-1, kl_tokens=[1]),
    dict(ce_tokens=1, mtp_tokens=1, kl_tokens=[]),
    dict(ce_tokens=1, mtp_tokens=1, kl_tokens=[1], qsa_weight=float('nan')),
])
def test_invalid_global_counts_and_weights_are_rejected(kwargs):
    with pytest.raises(ValueError):
        mixed_loss_numerator(torch.tensor(1.), torch.tensor(1.), [torch.tensor(1.)], **kwargs)
