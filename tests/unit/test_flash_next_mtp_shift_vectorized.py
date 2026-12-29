import pytest
import torch
from torch._dynamo.testing import CompileCounter

from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs
from qwen_sft.megatron.flash_next.mtp_shift_vectorized import make_next_input_valid, shift_mtp_inputs_masked


@pytest.mark.parametrize('lengths,valid', [((8, 8), (8, 7)), ((15, 1), (15, 0)),
                                           ((1, 1, 14), (0, 1, 14)), ((0, 16), (0, 16)),
                                           ((4, 3, 9), (2, 0, 8))])
def test_masked_shift_matches_reference_and_gradient(lengths, valid):
    torch.manual_seed(55)
    size = sum(lengths)
    hidden = torch.randn(size, 4, requires_grad=True)
    hidden_copy = hidden.detach().clone().requires_grad_(True)
    labels = torch.randint(31, (size,))
    mask = torch.rand(size)
    next_valid = make_next_input_valid(lengths, valid)
    ref = shift_mtp_inputs(hidden, labels, mask, lengths, valid_lengths=valid)
    got = shift_mtp_inputs_masked(hidden_copy, labels, mask, next_valid)
    for a, b in zip(ref.__dict__.values(), got.__dict__.values(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    ref.embeddings.square().sum().backward()
    got.embeddings.square().sum().backward()
    torch.testing.assert_close(hidden.grad, hidden_copy.grad, rtol=0, atol=0)


def test_mtp_mask_is_data_not_recompile_guard():
    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(shift_mtp_inputs_masked, backend=counter, dynamic=False, fullgraph=True)
    hidden = torch.randn(16, 4)
    labels = torch.arange(16)
    loss = torch.ones(16)
    for lengths, valid in [((8, 8), (8, 7)), ((8, 8), (8, 7)),
                           ((15, 1), (15, 0)), ((8, 8), (8, 7))]:
        next_valid = make_next_input_valid(lengths, valid)
        expected = shift_mtp_inputs(hidden, labels, loss, lengths, valid_lengths=valid)
        actual = compiled(hidden, labels, loss, next_valid)
        for a, b in zip(expected.__dict__.values(), actual.__dict__.values(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert counter.frame_count == 1


@pytest.mark.parametrize('lengths,valid', [((), ()), ((0,), (0,)), ((2,), (3,)), ((2, -1), (1, 0)),
                                          ((True,), (1,)), ((2, 3), (2,))])
def test_bad_segment_input_rejected(lengths, valid):
    with pytest.raises(ValueError, match='segment'):
        make_next_input_valid(lengths, valid)
