"""Contracts for the independent, document-local QSA reference."""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

_spec = importlib.util.spec_from_file_location("flash_next_qsa_reference", Path(__file__).parents[1] / "reference/flash_next_qsa.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ref
_spec.loader.exec_module(ref)


def inputs(length, *, seed=8, requires_grad=False):
    generator = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=requires_grad)
                 for shape in ((length, 2, 3), (length // 4, 3), (length, 4, 2), (length, 2, 2)))


def test_counts_include_single_block_and_exclude_mtp_tail():
    assert [ref.query_counts(n) for n in (3, 4, 8)] == [(0, 0), (1, 0), (5, 0)]
    assert ref.query_counts(4096) == (4093, 2045)
    assert ref.query_counts(4096, mtp=True) == (4092, 2044)
    assert tuple(2*x for x in ref.query_counts(2048)) == (4090, 0)
    assert tuple(2*x for x in ref.query_counts(2048, mtp=True)) == (4088, 0)


def test_pooling_uses_complete_blocks_and_keeps_double_precision():
    raw = torch.arange(10, dtype=torch.float64).view(5, 2).requires_grad_()
    assert ref.pool_raw_keys(raw[:3]).shape == (0, 2)
    pooled = ref.pool_raw_keys(raw)
    torch.testing.assert_close(pooled, torch.tensor([[3., 4.]], dtype=torch.float64))
    pooled.sum().backward()
    torch.testing.assert_close(raw.grad[-1], torch.zeros(2, dtype=torch.float64))
    torch.testing.assert_close(raw.grad[:4], torch.full((4, 2), 0.25, dtype=torch.float64))


def test_uniform_teacher_and_student_have_zero_kl_even_with_tail():
    iq = torch.zeros(11, 2, 3, dtype=torch.float64)
    ik = torch.zeros(2, 3, dtype=torch.float64)
    tq = torch.zeros(11, 4, 2, dtype=torch.float64)
    tk = torch.zeros(11, 2, 2, dtype=torch.float64)
    loss, rows = ref.document_kl(iq, ik, tq, tk)
    assert len(rows) == 8
    assert rows[-1].position == 10 and rows[-1].selected == (0, 1)
    torch.testing.assert_close(rows[-1].teacher, torch.tensor([.5, .5], dtype=torch.float64))
    torch.testing.assert_close(loss, torch.zeros((), dtype=torch.float64), atol=1e-14, rtol=0)


def test_teacher_max_pool_and_head_grouping_hand_example():
    iq, ik, tq, tk = inputs(8)
    iq.zero_(); ik.zero_(); tq.zero_(); tk.zero_()
    # Two query heads see the first KV group and two the second. Set logits
    # in the first group to log(4) for token 0, with scale explicitly one.
    tq[7, :, 0] = 1
    tk[0, 0, 0] = torch.log(torch.tensor(4., dtype=torch.float64))
    _, rows = ref.document_kl(iq, ik, tq, tk, attention_scale=1)
    # Mean over heads: token 0 has (4/11 + 1/8)/2 and every other
    # token has (1/11 + 1/8)/2. Max-pool then renormalize two blocks.
    a, b = (4/11 + 1/8)/2, (1/11 + 1/8)/2
    torch.testing.assert_close(rows[-1].teacher, torch.tensor([a/(a+b), b/(a+b)], dtype=torch.float64))
    assert rows[-1].loss > 0


def test_ties_are_stable_and_tail_does_not_form_a_block():
    iq, ik, tq, tk = inputs(11)
    iq.zero_(); ik.zero_()
    _, rows = ref.document_kl(iq, ik, tq, tk, budget_blocks=1)
    assert rows[-1].position == 10 and rows[-1].candidates == 2
    assert rows[-1].selected == (0,)
    assert all(row.loss.item() == 0 for row in rows)


def test_gradients_reach_student_both_sides_and_not_teacher():
    iq, ik, tq, tk = inputs(12, requires_grad=True)
    loss, rows = ref.document_kl(iq, ik, tq, tk)
    loss.backward()
    assert len(rows) == 9 and torch.isfinite(loss)
    assert iq.grad.abs().sum() > 0 and ik.grad.abs().sum() > 0
    assert tq.grad is None and tk.grad is None
    # Last incomplete query is excluded by the MTP mask.
    _, mtp_rows = ref.document_kl(iq, ik, tq, tk, mtp=True)
    assert len(mtp_rows) == len(rows) - 1


def test_double_finite_difference_with_fixed_selection():
    iq, ik, tq, tk = inputs(12)
    iq.requires_grad_(); ik.requires_grad_()
    loss, _ = ref.document_kl(iq, ik, tq, tk, budget_blocks=3)
    grad, = torch.autograd.grad(loss, iq)
    idx = tuple(torch.nonzero(grad.abs() > 1e-7)[0].tolist())
    h = 1e-5
    plus, minus = iq.detach().clone(), iq.detach().clone()
    plus[idx] += h; minus[idx] -= h
    finite = (ref.document_kl(plus, ik, tq, tk)[0] - ref.document_kl(minus, ik, tq, tk)[0]) / (2*h)
    torch.testing.assert_close(grad[idx], finite, rtol=1e-4, atol=1e-8)


def test_invalid_geometry_rejected():
    iq, ik, tq, tk = inputs(8)
    with pytest.raises(ValueError, match="incompatible"):
        ref.document_kl(iq, ik, tq[:, :3], tk)
    with pytest.raises(ValueError):
        ref.query_counts(10, budget_blocks=0)


def test_student_selects_blocks_and_masks_unselected_student_gradients():
    iq = torch.ones(12, 1, 1, dtype=torch.float64, requires_grad=True)
    ik = torch.tensor([[1.], [3.], [2.]], dtype=torch.float64, requires_grad=True)
    tq = torch.zeros(12, 1, 1, dtype=torch.float64)
    tk = torch.zeros(12, 1, 1, dtype=torch.float64)
    _, rows = ref.document_kl(iq, ik, tq, tk, budget_blocks=2)
    last = rows[-1]
    assert last.candidates == 3 and last.selected == (1, 2)
    last.loss.backward()
    assert ik.grad[0].item() == 0
    assert ik.grad[1].item() != 0 and ik.grad[2].item() != 0
    assert iq.grad[-1].item() != 0


def test_each_document_restarts_block_boundaries_and_respects_mtp_tail():
    a, b = inputs(7, seed=21), inputs(12, seed=22)
    _, a_rows = ref.document_kl(*a)
    b_loss, b_rows = ref.document_kl(*b)
    assert [x.position for x in a_rows] == [3, 4, 5, 6]
    assert b_rows[0].position == 3 and b_rows[-1].position == 11
    # Processing a changed neighboring document does not alter B's results.
    changed_a = tuple(x * 100 for x in a)
    ref.document_kl(*changed_a)
    b_loss_again, b_rows_again = ref.document_kl(*b)
    torch.testing.assert_close(b_loss, b_loss_again)
    assert [x.selected for x in b_rows] == [x.selected for x in b_rows_again]
    _, mtp_rows = ref.document_kl(*b, mtp=True)
    assert mtp_rows[-1].position == 10


def test_future_teacher_token_does_not_affect_current_query():
    iq, ik, tq, tk = inputs(12)
    _, before = ref.document_kl(iq, ik, tq, tk)
    modified = tk.clone()
    modified[11] *= 100
    _, after = ref.document_kl(iq, ik, tq, modified)
    torch.testing.assert_close(before[5].teacher, after[5].teacher)
    torch.testing.assert_close(before[5].loss, after[5].loss)


def _chunked_fixture(*, dtype=torch.float64, requires_grad=True):
    generator = torch.Generator().manual_seed(142)
    lengths, valid = [13, 12, 2], [11, 12, 0]
    iq = torch.randn((27, 2, 3), generator=generator, dtype=dtype, requires_grad=requires_grad)
    keys = [torch.randn((n // 4, 3), generator=generator, dtype=dtype, requires_grad=requires_grad) for n in valid]
    tq = torch.randn((27, 4, 2), generator=generator, dtype=dtype, requires_grad=requires_grad)
    tk = torch.randn((27, 2, 2), generator=generator, dtype=dtype, requires_grad=requires_grad)
    return iq, keys, tq, tk, lengths, valid


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("chunk", [1, 3, 32])
def test_chunked_loss_matches_independent_reference_and_gradients(mtp, chunk):
    from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss

    iq, keys, tq, tk, lengths, valid = _chunked_fixture()
    actual = qsa_kl_loss(iq, keys, tq, tk, lengths, valid_lengths=valid, budget_blocks=2,
                         query_chunk=chunk, mtp=mtp, record_selections=True)
    expected = iq.sum() * 0
    rows = []
    offset = 0
    for doc, (physical, real, k) in enumerate(zip(lengths, valid, keys)):
        part, doc_rows = ref.document_kl(iq[offset:offset+real], k, tq[offset:offset+real],
                                         tk[offset:offset+real], budget_blocks=2, mtp=mtp)
        expected = expected + part
        rows.extend((doc, x.position, x.selected) for x in doc_rows)
        offset += physical
    assert actual.selections == tuple(rows)
    assert actual.valid_queries == len(rows)
    assert actual.pruned_queries == sum(x.candidates > 2 for real in valid
                                         for x in ref.document_kl(*inputs(real), budget_blocks=2, mtp=mtp)[1])
    torch.testing.assert_close(actual.loss_sum, expected, rtol=1e-12, atol=1e-12)
    actual_grad = torch.autograd.grad(actual.loss_sum, (iq, *keys), retain_graph=True)
    expected_grad = torch.autograd.grad(expected, (iq, *keys))
    for a, e in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, e, rtol=1e-11, atol=1e-11)
    assert torch.autograd.grad(actual.loss_sum, (tq, tk), allow_unused=True) == (None, None)
    assert actual_grad[0][11:13].count_nonzero() == 0


def test_chunked_zero_query_and_invalid_lengths():
    from qwen_sft.megatron.flash_next.qsa_loss import pool_raw_keys, qsa_kl_loss

    iq, keys, tq, tk, _, _ = _chunked_fixture()
    result = qsa_kl_loss(iq[:2], [keys[-1]], tq[:2], tk[:2], [2], valid_lengths=[0])
    assert result.valid_queries == result.pruned_queries == 0
    assert result.loss_sum.item() == 0
    result.loss_sum.backward()
    assert pool_raw_keys(iq[:3, 0]).shape == (0, 3)
    with pytest.raises(ValueError, match="segment lengths"):
        qsa_kl_loss(iq, keys, tq, tk, [13, 12, 2], valid_lengths=[14, 12, 0])


def test_chunked_float32_matches_reference_and_gradient():
    from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss

    iq, keys, tq, tk, lengths, valid = _chunked_fixture(dtype=torch.float32)
    actual = qsa_kl_loss(iq, keys, tq, tk, lengths, valid_lengths=valid, budget_blocks=2, query_chunk=4)
    first, _ = ref.document_kl(iq[:11], keys[0], tq[:11], tk[:11], budget_blocks=2)
    second, _ = ref.document_kl(iq[13:25], keys[1], tq[13:25], tk[13:25], budget_blocks=2)
    expected = first + second + keys[-1].sum() * 0
    torch.testing.assert_close(actual.loss_sum, expected, atol=1e-6, rtol=1e-5)
    ag = torch.autograd.grad(actual.loss_sum, (iq, *keys), retain_graph=True)
    eg = torch.autograd.grad(expected, (iq, *keys))
    for a, e in zip(ag, eg):
        torch.testing.assert_close(a, e, atol=1e-5, rtol=1e-4)


def test_chunked_uses_upstream_topk_ids_for_ties_and_keeps_score_gradients():
    from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss

    length, budget = 16, 2
    iq = torch.ones(length, 1, 1, requires_grad=True)
    keys = torch.ones(4, 1, requires_grad=True)
    tq = torch.zeros(length, 1, 1)
    tq[-1] = 1
    tk = torch.zeros(length, 1, 1)
    tk[8:12] = 1
    ids = torch.full((length, budget), -1, dtype=torch.int64)
    for p in range(length):
        count = (p + 1) // 4
        # Match the pinned implementation's padded width and topk tie behavior.
        scores = torch.zeros(4).masked_fill(torch.arange(4) >= count, -torch.inf)
        values, chosen = scores.topk(budget)
        ids[p, :torch.isfinite(values).sum()] = chosen[torch.isfinite(values)]
    # A valid tied topk outcome reported by the main attention; PyTorch
    # documents no stable indices for ties, so make the case version-independent.
    ids[-1] = torch.tensor([2, 3])
    actual = qsa_kl_loss(iq, [keys], tq, tk, [length], budget_blocks=budget, query_chunk=3,
                         selected_block_ids=[ids], record_selections=True)
    fallback = qsa_kl_loss(iq, [keys], tq, tk, [length], budget_blocks=budget,
                           record_selections=True)
    assert actual.selections[-1] == (0, 15, (2, 3))
    assert fallback.selections[-1] == (0, 15, (0, 1))
    assert actual.loss_sum.item() > 0
    actual.loss_sum.backward()
    assert keys.grad[:2].count_nonzero() == 0
    assert keys.grad[2:].count_nonzero() == 2


def test_chunked_rejects_incorrect_upstream_selection():
    from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss

    iq, ik, tq, tk = inputs(8)
    ids = torch.full((8, 2), -1, dtype=torch.int64)
    ids[3:7, 0] = 0
    ids[7] = torch.tensor([0, 1])
    qsa_kl_loss(iq, [ik], tq, tk, [8], budget_blocks=2, selected_block_ids=[ids])
    for bad_last in ([0, 0], [0, 2], [0, -1], [0, -2]):
        bad = ids.clone()
        bad[7] = torch.tensor(bad_last)
        with pytest.raises(ValueError, match="selected block IDs"):
            qsa_kl_loss(iq, [ik], tq, tk, [8], budget_blocks=2, selected_block_ids=[bad])
