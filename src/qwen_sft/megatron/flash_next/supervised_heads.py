"""Opt-in fixed-slot LM heads for masked Flash-Next SFT.

Every rank still invokes the shared output layer twice. Empty local masks use
dummy rows, preserving the autograd graph and FSDP collective order. If a
microbatch exceeds the fixed slot capacity, that head falls back to dense rows.
"""

from dataclasses import dataclass

import torch

from .loss_step import mtp_supervision_mask


@dataclass(frozen=True)
class HeadSelection:
    indices: torch.Tensor
    count: int


def prepare_selections(batch, slots, *, device):
    """Build static-size device indices from the staged CPU supervision masks."""
    if type(slots) is not int or slots < 1:
        raise ValueError('head slots must be a positive integer')
    mask = batch.loss_mask
    if mask.ndim != 2 or mask.shape[0] != 1 or mask.device.type != 'cpu' or slots > mask.shape[1]:
        raise ValueError('fixed head slots require a staged CPU batch and cannot exceed physical length')
    mtp = mtp_supervision_mask(batch)

    def build(actual):
        positions = torch.nonzero(actual[0], as_tuple=True)[0]
        count = positions.numel()
        if count > slots:
            return None  # Same output-module call as the other branch, using dense rows.
        indices = torch.zeros(slots, dtype=torch.long)
        indices[:count] = positions
        return HeadSelection(indices.to(device=device, non_blocking=True), count)

    return {'main': build(mask), 'mtp': build(mtp)}


def describe_selections(batch, slots, selections):
    """Describe actual projected rows and this recipe's useful model rows.

    Compact heads count only supervised rows as useful, while a dense fallback
    uses the legacy nonpadding definition. Dummy fixed slots are never useful.
    """
    physical, real = batch.input_ids.shape[1], batch.lengths.physical
    segments = tuple(batch.segment_lengths) or tuple(n for n in (real, physical - real) if n)
    offset = mtp_useful = 0
    for length in segments:
        if offset + length <= real:
            mtp_useful += max(0, length - 1)
        offset += length
    main_count = int(batch.loss_mask.sum().item())
    mtp_count = int(mtp_supervision_mask(batch).sum().item())
    result = {}
    for name, supervised, dense_useful in (('main', main_count, real), ('mtp', mtp_count, mtp_useful)):
        selected = selections[name]
        if selected is not None and selected.count != supervised:
            raise ValueError('selection count differs from supervision mask')
        result[name] = {'mode': 'dense_fallback' if selected is None else 'fixed_slots',
                        'projected_rows': physical if selected is None else slots,
                        'supervised_rows': supervised,
                        'useful_rows': dense_useful if selected is None else supervised}
    return result


def project_masked_losses(language, hidden, labels, selection, *, project_logits, observe=None,
                          compute_loss=None):
    """Project fixed slots and scatter masked CE back to the original shape.

    Only losses at supervised rows are preserved; all other loss positions are
    zero. Callers must apply the same mask as used to prepare ``selection``.
    Dense fallback preserves the original per-position loss values.
    """
    if compute_loss is None:
        compute_loss = language.compute_language_model_loss
    if not callable(compute_loss):
        raise ValueError('head loss function must be callable')
    if selection is None:
        logits = project_logits(language, hidden, None, None)
        if observe is not None:
            observe(hidden, logits)
        return compute_loss(labels, logits)
    if (not isinstance(selection, HeadSelection) or hidden.ndim != 3 or hidden.shape[1] != 1
            or labels.shape != (1, hidden.shape[0]) or selection.indices.ndim != 1
            or selection.indices.dtype != torch.long or selection.indices.device != hidden.device
            or type(selection.count) is not int or not 0 <= selection.count <= selection.indices.numel()):
        raise ValueError('invalid supervised head selection')
    selected_hidden = hidden.index_select(0, selection.indices)
    selected_labels = labels.index_select(1, selection.indices)
    logits = project_logits(language, selected_hidden, None, None)
    if observe is not None:
        observe(selected_hidden, logits)
    losses = compute_loss(selected_labels, logits)
    if losses.shape != (1, selection.indices.numel()):
        raise ValueError('projected CE shape does not match selection')
    is_dummy = torch.arange(selection.indices.numel(), device=hidden.device) >= selection.count
    losses = losses.masked_fill(is_dummy.unsqueeze(0), 0)
    return losses.new_zeros(labels.shape).index_add(1, selection.indices, losses)
