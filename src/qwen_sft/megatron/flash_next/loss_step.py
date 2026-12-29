"""Loss callback contract for the Flash-Next model and native PP=1 schedule.

The model must return per-position CE values for both heads and one unnormalised
KL plus query count per indexer. This contract is not connected to the native
model until the MTP decoder and indexer paths are installed.
"""
from typing import NamedTuple

import torch

from .objective import mixed_loss_numerator
from .update_batch import batch_loss_counts


class FlashNextLossOutput(NamedTuple):
    """Flat tensor outputs so Megatron FSDP can attach pre-backward hooks."""
    ce: torch.Tensor
    mtp: torch.Tensor
    qsa_0: torch.Tensor
    qsa_1: torch.Tensor
    qsa_2: torch.Tensor
    qsa_3: torch.Tensor
    qsa_4: torch.Tensor
    qsa_5: torch.Tensor
    qsa_6: torch.Tensor
    qsa_7: torch.Tensor
    qsa_8: torch.Tensor
    qsa_9: torch.Tensor
    qsa_10: torch.Tensor
    qsa_11: torch.Tensor
    qsa_12: torch.Tensor
    qsa_queries: tuple[int, ...]

    @property
    def qsa_sums(self):
        return tuple(self[2:15])

    @classmethod
    def create(cls, ce, mtp, qsa_sums, qsa_queries):
        sums, queries = tuple(qsa_sums), tuple(qsa_queries)
        if len(sums) != 13 or len(queries) != 13:
            raise ValueError('Flash-Next requires exactly 13 QSA outputs and counts')
        return cls(ce, mtp, *sums, queries)


def mtp_supervision_mask(batch):
    """Shift an already next-token mask once within each real document."""
    # This also validates physical lengths, segment boundaries and padding.
    batch_loss_counts(batch)
    original = batch.loss_mask
    shifted = torch.zeros_like(original)
    real = batch.lengths.physical
    segments = tuple(batch.segment_lengths) or ((real,) if real else ())
    offset = 0
    for length in segments:
        if offset >= real:
            break
        if length > 1:
            shifted[0, offset:offset + length - 1] = original[0, offset + 1:offset + length]
        offset += length
    return shifted


def flash_next_loss(output, *, batch, global_counts, mtp_weight=0.1, qsa_weight=0.01,
                    loss_reports=None, auxiliary_reports=None, head_execution=None):
    """Return native ``(numerator, local_ce_count, {'lm loss': [sum,count]})``.

    The native schedule must use ``calculate_per_token_loss=True``. The caller
    stages the whole optimizer update and reduces global_counts across ordinary
    data parallel ranks before any forward/backward work.
    """
    if not isinstance(output, FlashNextLossOutput):
        raise TypeError('Flash-Next model must return FlashNextLossOutput')
    local = batch_loss_counts(batch)
    if len(output.qsa_sums) != 13 or output.qsa_queries != local.qsa or len(global_counts.qsa) != 13:
        raise ValueError('QSA loss counts differ from packed batch counts')
    if (global_counts.ce < local.ce or global_counts.mtp < local.mtp
            or any(total < part for total, part in zip(global_counts.qsa, local.qsa, strict=True))):
        raise ValueError('global counts cannot be smaller than local counts')
    if output.ce.shape != batch.loss_mask.shape or output.mtp.shape != batch.loss_mask.shape:
        raise ValueError('CE and MTP loss tensors must match the physical batch')
    if output.ce.device != output.mtp.device or any(x.device != output.ce.device or x.numel() != 1
                                                     for x in output.qsa_sums):
        raise ValueError('loss values must share a device and QSA losses must be scalar')
    ce_mask = batch.loss_mask.to(device=output.ce.device, dtype=torch.bool)
    mtp_mask = mtp_supervision_mask(batch).to(device=output.ce.device, dtype=torch.bool)
    ce_sum = output.ce.float().masked_fill(~ce_mask, 0).sum()
    mtp_sum = output.mtp.float().masked_fill(~mtp_mask, 0).sum()
    qsa_sums = tuple(x.float().reshape(()) for x in output.qsa_sums)
    numerator = mixed_loss_numerator(ce_sum, mtp_sum, qsa_sums, ce_tokens=global_counts.ce,
                                     mtp_tokens=global_counts.mtp, kl_tokens=global_counts.qsa,
                                     mtp_weight=mtp_weight, qsa_weight=qsa_weight)
    local_tokens = torch.tensor(local.ce, device=output.ce.device, dtype=torch.int32)
    report = torch.stack((ce_sum.detach(), local_tokens.to(dtype=ce_sum.dtype)))
    if loss_reports is not None:
        loss_reports.append(report)
    if auxiliary_reports is not None:
        aux = {'mtp_sum': mtp_sum.detach(), 'mtp_tokens': local.mtp,
               'qsa_sums': tuple(x.detach() for x in qsa_sums), 'qsa_queries': local.qsa}
        if head_execution is not None:
            aux['head_execution'] = head_execution
        auxiliary_reports.append(aux)
    return numerator, local_tokens, {'lm loss': report}
