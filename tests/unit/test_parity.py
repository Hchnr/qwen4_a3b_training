import math

import pytest

torch = pytest.importorskip("torch")

from qwen4_train.evaluation.parity import compare_routers, compare_tensors


def test_tensor_comparison_handles_strided_chunks_and_zero_reference():
    reference = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2).T
    actual = reference - 2

    assert compare_tensors(actual, reference, chunk_elements=3) == pytest.approx({
        "relative_l2": math.sqrt(24 / 91), "max_abs": 2,
    })
    assert compare_tensors(torch.tensor(2.0), torch.tensor(0.0), chunk_elements=1) == {
        "relative_l2": 2e12, "max_abs": 2,
    }


@pytest.mark.parametrize(("actual", "reference", "match"), [
    ([1.0], torch.tensor([1.0]), "floating-point"),
    (torch.tensor([1.0]), torch.tensor([[1.0]]), "identical nonempty"),
    (torch.empty(0), torch.empty(0), "identical nonempty"),
    (torch.tensor([1.0, math.inf]), torch.ones(2), "finite"),
    (torch.ones(2), torch.tensor([1.0, math.nan]), "finite"),
])
def test_tensor_comparison_rejects_invalid_captures(actual, reference, match):
    with pytest.raises(ValueError, match=match):
        compare_tensors(actual, reference, chunk_elements=1)


def test_router_metrics_use_unordered_sets_and_boundary_margins():
    actual = torch.tensor([[12.0, 6, 2, 0], [3, 0, 2, 1], [4, 3, 2, 1]])
    reference = torch.tensor([[12.0, 6, 2, 0], [3, 2, 1, 0], [1, 2, 3, 4]])
    routes = torch.tensor([[0, 1], [0, 2], [0, 1]])
    expected_routes = torch.tensor([[1, 0], [0, 1], [2, 3]], dtype=torch.int32)

    report = compare_routers(actual, reference, routes, expected_routes, chunk_tokens=2)

    assert report["logits"] == compare_tensors(actual, reference)
    assert report["exact_set_match_rate"] == 1 / 3
    assert report["mean_topk_overlap"] == 0.5
    assert report["first_differing_token"] == 1
    assert report["actual_margin"] == {"min": 1, "mean": 2, "max": 4,
                                       "first_margin_where_differs": 1, "largest_margin_where_differs": 1}
    assert report["reference_margin"] == report["actual_margin"]
    assert report["actual_score_order"] == report["reference_score_order"] == {
        "exact_set_match_rate": 1, "first_differing_token": None,
        "observed_vs_raw_exact_set_match_rate": 1, "observed_vs_softmax_exact_set_match_rate": 1,
    }


def test_router_score_order_captures_ties_created_by_fp32_softmax():
    logits = torch.tensor([[0.0, -400, -401, -402], [0.0, -401, -400, -402], [0.0, -401, -402, -400]])
    raw = logits.topk(2, dim=-1).indices
    softmax = logits.softmax(dim=-1).topk(2, dim=-1).indices
    matches = (raw.sort(dim=-1).values == softmax.sort(dim=-1).values).all(dim=-1)

    report = compare_routers(logits, logits, raw, softmax, chunk_tokens=2)

    assert report["actual_score_order"]["exact_set_match_rate"] == matches.sum().item() / 3
    assert report["actual_score_order"]["first_differing_token"] == (~matches).nonzero()[0, 0].item()
    assert report["actual_score_order"]["observed_vs_raw_exact_set_match_rate"] == 1
    assert report["reference_score_order"]["observed_vs_softmax_exact_set_match_rate"] == 1


def test_router_report_omits_boundary_margin_when_all_experts_are_selected():
    scores = torch.tensor([[4.0, 2.0]])
    report = compare_routers(scores, scores, torch.tensor([[0, 1]]), torch.tensor([[1, 0]]))

    assert report["actual_margin"] is None and report["reference_margin"] is None
    assert report["first_differing_token"] is None


@pytest.mark.parametrize(("actual_routes", "match"), [
    (torch.tensor([[0.0, 1.0]]), "integer route IDs"),
    (torch.tensor([[0], [1]]), "shape"),
    (torch.tensor([[0, 0]]), "distinct"),
    (torch.tensor([[0, -1]]), "index range"),
    (torch.tensor([[0, 3]]), "index range"),
])
def test_router_metrics_reject_invalid_expert_ids(actual_routes, match):
    scores = torch.tensor([[3.0, 2.0, 1.0]])
    reference_routes = torch.tensor([[0, 1]])

    with pytest.raises(ValueError, match=match):
        compare_routers(scores, scores, actual_routes, reference_routes)
