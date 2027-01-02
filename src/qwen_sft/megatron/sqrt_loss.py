"""Square-root weighting of independently packed, shifted SFT samples."""

from contextlib import contextmanager
from contextvars import ContextVar
from unittest.mock import patch

import torch


_pending_weights = ContextVar("qwen_sqrt_loss_weights", default=None)


def sqrt_token_weights(loss_mask, segment_lengths):
    """Count supervised targets within each physical span, including alignment gaps."""
    if (loss_mask.device.type != "cpu" or loss_mask.ndim != 2 or loss_mask.size(0) != 1
            or not segment_lengths or min(segment_lengths) <= 0 or sum(segment_lengths) != loss_mask.numel()):
        raise ValueError("sqrt loss requires one packed CPU mask with complete segment boundaries")
    if not ((loss_mask == 0) | (loss_mask == 1)).all():
        raise ValueError("sqrt loss expects a binary supervision mask")
    # Count on the host while the mask is still available there. Empty padding
    # segments have zero numerator and denominator, including in an all-padding pack.
    weights = loss_mask.to(dtype=torch.float32, copy=True)
    for segment in weights.flatten().split(segment_lengths):
        segment.mul_(segment.sum().clamp_min_(1).rsqrt_())
    return weights


def report_sqrt_loss(numerator, weights, weighted_loss_reports):
    """Return the additive pair Megatron sums over microbatches and data ranks."""
    pending = _pending_weights.get()
    if pending is None:
        raise RuntimeError("sqrt loss requires the weighted gradient finalizer")
    denominator = weights.sum()
    pending.append(denominator)
    report = torch.stack((numerator.detach(), denominator))
    if weighted_loss_reports is not None:
        weighted_loss_reports.append(report)
    return {"lm loss": report}


@contextmanager
def sqrt_gradient_normalization(transformer):
    """Keep Megatron's integer schedule count, replacing only its final divisor."""
    from megatron.training import training

    if not transformer.calculate_per_token_loss or transformer.finalize_model_grads_func is not None:
        raise ValueError("sqrt loss requires native summed gradients and the default Megatron finalizer")
    native = training.finalize_model_grads
    pending = []

    def finalize(model, num_tokens=None, *args, **kwargs):
        if num_tokens is None or not pending:
            raise RuntimeError("Missing square-root weights for the current optimizer update")
        # The native schedule uses int32 for total_num_tokens. Bypass that cast
        # and reuse the native DP all-reduce, gradient scaling and mesh handling.
        denominator = torch.stack(pending).sum()
        pending.clear()
        return native(model, denominator, *args, **kwargs)

    token = _pending_weights.set(pending)
    try:
        with patch.object(training, "finalize_model_grads", finalize):
            yield
            if pending:
                raise RuntimeError("Megatron did not finalize the square-root loss gradients")
    finally:
        _pending_weights.reset(token)
