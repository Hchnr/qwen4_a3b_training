"""Numerators for Flash-Next losses normalized by Megatron's token count."""

import math


def mixed_loss_numerator(ce_sum, mtp_sum, kl_sums, *, ce_tokens, mtp_tokens, kl_tokens,
                         mtp_weight=0.1, qsa_weight=0.01):
    """Return a local loss sum for a later global division by ``ce_tokens``.

    Counts are global across ordinary DP ranks and all microbatches in the
    optimizer update. Each input sum is local and remains attached to its graph.
    The caller must ensure Megatron divides the aggregated gradient by C once.
    """
    kl_sums, kl_tokens = tuple(kl_sums), tuple(kl_tokens)
    if not kl_sums or len(kl_sums) != len(kl_tokens):
        raise ValueError("one global count is required per QSA loss")
    if type(ce_tokens) is not int or ce_tokens <= 0:
        raise ValueError("global CE token count must be positive")
    if any(type(n) is not int or n < 0 for n in (mtp_tokens, *kl_tokens)):
        raise ValueError("auxiliary token counts must be nonnegative integers")
    if any(not math.isfinite(w) or w < 0 for w in (mtp_weight, qsa_weight)):
        raise ValueError("loss weights must be finite and nonnegative")
    result = ce_sum + (mtp_weight * ce_tokens / mtp_tokens if mtp_tokens else 0.0) * mtp_sum
    scale = qsa_weight / len(kl_sums)
    for loss, count in zip(kl_sums, kl_tokens, strict=True):
        result = result + (scale * ce_tokens / count if count else 0.0) * loss
    return result
