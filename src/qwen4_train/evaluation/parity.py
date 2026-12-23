"""Measure differences between captured Qwen4 CPU tensors and router decisions."""

import math

import torch


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _validate_pair(actual: torch.Tensor, reference: torch.Tensor) -> None:
    for tensor in (actual, reference):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise ValueError("expected floating-point tensors")
        if tensor.device.type != "cpu" or tensor.layout != torch.strided:
            raise ValueError("expected dense CPU tensors")
    if actual.shape != reference.shape or not actual.numel():
        raise ValueError("expected identical nonempty tensor shapes")


def _flat_chunk(tensor: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    if tensor.is_contiguous():
        return tensor.view(-1)[start:stop].double()
    return tensor.take(torch.arange(start, stop)).double()


def compare_tensors(
    actual: torch.Tensor, reference: torch.Tensor, *, chunk_elements: int = 262_144,
) -> dict[str, float]:
    """Compare all elements using bounded FP64 chunks and a 1e-12 norm floor."""
    _validate_pair(actual, reference)
    if type(chunk_elements) is not int or chunk_elements < 1:
        raise ValueError("chunk_elements must be a positive integer")

    actual, reference = actual.detach(), reference.detach()
    error_sq = reference_sq = max_abs = 0.0
    for start in range(0, actual.numel(), chunk_elements):
        stop = min(start + chunk_elements, actual.numel())
        a = _flat_chunk(actual, start, stop)
        b = _flat_chunk(reference, start, stop)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("comparison tensors must be finite")
        delta = a - b
        error_sq += delta.square().sum().item()
        reference_sq += b.square().sum().item()
        max_abs = max(max_abs, delta.abs().max().item())
    if not math.isfinite(error_sq) or not math.isfinite(reference_sq):
        raise ValueError("comparison norms exceed FP64 range")
    return {"relative_l2": math.sqrt(error_sq) / max(math.sqrt(reference_sq), 1e-12), "max_abs": max_abs}


def _sorted_routes(routes: torch.Tensor, experts: int) -> torch.Tensor:
    ordered = routes.long().sort(dim=-1).values
    if (ordered[..., 0] < 0).any() or (ordered[..., -1] >= experts).any():
        raise ValueError("route IDs must be in the expert index range")
    if (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError("route IDs must be distinct for every token")
    return ordered


def _first_difference(matches: torch.Tensor) -> int | None:
    positions = (~matches).nonzero()
    return int(positions[0, 0]) if positions.numel() else None


def _score_order(logits: torch.Tensor, routes: torch.Tensor, route_mismatches: torch.Tensor, chunk_tokens: int):
    tokens, experts = logits.shape
    topk = routes.shape[1]
    has_margin = topk < experts
    raw_vs_softmax = torch.empty(tokens, dtype=torch.bool)
    margins = torch.empty(tokens, dtype=torch.float64) if has_margin else None
    observed_raw_matches = observed_softmax_matches = 0
    for start in range(0, tokens, chunk_tokens):
        chunk = slice(start, start + chunk_tokens)
        scores = logits[chunk].detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("router logits must be finite in FP32")
        raw_set = scores.topk(topk, dim=-1).indices.sort(dim=-1).values
        softmax_set = scores.softmax(dim=-1).topk(topk, dim=-1).indices.sort(dim=-1).values
        observed_set = routes[chunk].long().sort(dim=-1).values
        raw_vs_softmax[chunk] = (raw_set == softmax_set).all(dim=-1)
        observed_raw_matches += (observed_set == raw_set).all(dim=-1).sum().item()
        observed_softmax_matches += (observed_set == softmax_set).all(dim=-1).sum().item()
        if margins is not None:
            boundary = scores.topk(topk + 1, dim=-1).values[:, -2:].double()
            margins[chunk] = boundary[:, 0] - boundary[:, 1]

    order = {
        "exact_set_match_rate": raw_vs_softmax.sum().item() / tokens,
        "first_differing_token": _first_difference(raw_vs_softmax),
        "observed_vs_raw_exact_set_match_rate": observed_raw_matches / tokens,
        "observed_vs_softmax_exact_set_match_rate": observed_softmax_matches / tokens,
    }
    if margins is None:
        return order, None
    differing = margins[route_mismatches]
    return order, {
        "min": margins.min().item(),
        "mean": margins.mean().item(),
        "max": margins.max().item(),
        "first_margin_where_differs": differing[0].item() if differing.numel() else None,
        "largest_margin_where_differs": differing.max().item() if differing.numel() else None,
    }


def compare_routers(
    actual_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    actual_routes: torch.Tensor,
    reference_routes: torch.Tensor,
    *,
    chunk_tokens: int = 128,
) -> dict:
    """Compare [tokens, experts] scores and observed [tokens, topk] expert sets.

    Margins use the FP32 raw score gap at the top-k boundary. Score order compares
    raw FP32 and FP32-softmax top-k on each capture's own scores, including ties.
    Token positions are zero-based.
    """
    _validate_pair(actual_logits, reference_logits)
    if actual_logits.ndim != 2:
        raise ValueError("router logits must have shape [tokens, experts]")
    if type(chunk_tokens) is not int or chunk_tokens < 1:
        raise ValueError("chunk_tokens must be a positive integer")
    tokens, experts = actual_logits.shape
    for routes in (actual_routes, reference_routes):
        if (
            not isinstance(routes, torch.Tensor) or routes.device.type != "cpu"
            or routes.layout != torch.strided or routes.dtype not in _INTEGER_DTYPES
        ):
            raise ValueError("expected dense CPU integer route IDs")
        if routes.ndim != 2 or routes.shape[0] != tokens or not 1 <= routes.shape[1] <= experts:
            raise ValueError("route IDs must have shape [tokens, topk] with 1 <= topk <= experts")
    if actual_routes.shape != reference_routes.shape:
        raise ValueError("observed route shapes must match")

    topk = actual_routes.shape[1]
    matching = torch.empty(tokens, dtype=torch.bool)
    overlap = 0
    for start in range(0, tokens, chunk_tokens):
        chunk = slice(start, start + chunk_tokens)
        actual = _sorted_routes(actual_routes[chunk], experts)
        reference = _sorted_routes(reference_routes[chunk], experts)
        matching[chunk] = (actual == reference).all(dim=-1)
        indices = torch.searchsorted(reference, actual).clamp(max=topk - 1)
        overlap += (reference.gather(-1, indices) == actual).sum().item()

    mismatches = ~matching
    actual_order, actual_margin = _score_order(actual_logits, actual_routes, mismatches, chunk_tokens)
    reference_order, reference_margin = _score_order(reference_logits, reference_routes, mismatches, chunk_tokens)
    return {
        "tokens": tokens,
        "experts": experts,
        "topk": topk,
        "logits": compare_tensors(actual_logits, reference_logits),
        "exact_set_match_rate": matching.sum().item() / tokens,
        "mean_topk_overlap": overlap / (tokens * topk),
        "first_differing_token": _first_difference(matching),
        "actual_margin": actual_margin,
        "reference_margin": reference_margin,
        "actual_score_order": actual_order,
        "reference_score_order": reference_order,
    }
