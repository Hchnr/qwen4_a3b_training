"""Experimental fixed-shape MTP shifting using an eagerly prepared validity mask.

This helper is not installed in any model or recipe. The caller must build the
mask from the same validated packed-document boundaries as the labels and
embeddings and preserve it unchanged until backward completes.
"""
from dataclasses import dataclass

import torch

from .mtp import ShiftedMTPInputs


_MTP_SHIFT_TOKEN = object()


def make_next_input_valid(segment_lengths, valid_lengths, *, device='cpu'):
    """Return one bool per physical position, with no cross-document shift."""
    lengths, valid = tuple(segment_lengths), tuple(valid_lengths)
    if (not lengths or len(lengths) != len(valid)
            or any(type(n) is not int or n < 0 for n in lengths + valid)
            or any(real > length for real, length in zip(valid, lengths)) or sum(lengths) == 0):
        raise ValueError('invalid packed segment lengths')
    mask = torch.zeros(sum(lengths), dtype=torch.bool, device='cpu')
    offset = 0
    for physical, real in zip(lengths, valid):
        mask[offset:offset + max(0, real - 1)] = True
        offset += physical
    return mask.to(device=device, non_blocking=False)


@dataclass(frozen=True)
class PreparedMTPShift:
    """A per-call mask tied to the physical and valid segment geometry."""
    mask: torch.Tensor
    segment_lengths: tuple[int, ...]
    valid_lengths: tuple[int, ...]
    version: int
    _identity: int
    _data_ptr: int
    _geometry: tuple[tuple[int, ...], tuple[int, ...]]
    _token: object


def prepare_mtp_shift(segment_lengths, valid_lengths, *, device):
    lengths, valid = tuple(segment_lengths), tuple(valid_lengths)
    mask = make_next_input_valid(lengths, valid, device=device)
    if mask.is_inference():
        raise ValueError('MTP shift mask must use version-tracked tensor storage')
    return PreparedMTPShift(mask, lengths, valid, mask._version, id(mask), mask.data_ptr(),
                            (lengths, valid), _MTP_SHIFT_TOKEN)


def validate_prepared_mtp_shift(prepared, metadata, *, device, total):
    """Check batch binding and version without a GPU data readback.

    Ordinary in-place mutation is detected. As with PyTorch saved tensors,
    mutation through `.data` or a raw device pointer is unsupported.
    """
    if not isinstance(metadata, dict) or set(metadata) != {'segment_lengths', 'valid_lengths'}:
        raise ValueError('invalid, mismatched or modified prepared MTP shift mask')
    try:
        lengths, valid = tuple(metadata['segment_lengths']), tuple(metadata['valid_lengths'])
    except TypeError as exc:
        raise ValueError('invalid, mismatched or modified prepared MTP shift mask') from exc
    if (not isinstance(prepared, PreparedMTPShift) or prepared._token is not _MTP_SHIFT_TOKEN
            or prepared.segment_lengths != lengths or prepared.valid_lengths != valid
            or prepared._geometry != (prepared.segment_lengths, prepared.valid_lengths)
            or not isinstance(prepared.mask, torch.Tensor)
            or prepared.mask.dtype != torch.bool or prepared.mask.device != device
            or prepared.mask.shape != (total,) or not prepared.mask.is_contiguous()
            or id(prepared.mask) != prepared._identity or prepared.mask.data_ptr() != prepared._data_ptr
            or prepared.mask.is_inference()
            or prepared.mask._version != prepared.version):
        raise ValueError('invalid, mismatched or modified prepared MTP shift mask')
    return prepared.mask


def shift_mtp_inputs_masked(embeddings, labels, loss_mask, next_input_valid):
    """Shift by one with a prevalidated, device-resident boundary mask.

    Fixed input shapes do not specialize the tensor contents. The caller owns
    semantic validation of the mask, including zeros at segment boundaries.
    """
    if (embeddings.ndim != 2 or embeddings.shape[0] == 0 or labels.ndim != 1 or loss_mask.ndim != 1
            or labels.shape[0] != embeddings.shape[0] or loss_mask.shape != labels.shape
            or next_input_valid.dtype != torch.bool or next_input_valid.shape != labels.shape
            or labels.device != embeddings.device or loss_mask.device != embeddings.device
            or next_input_valid.device != embeddings.device):
        raise ValueError('invalid MTP shift tensor geometry')
    shifted_embeddings = torch.cat((embeddings[1:], embeddings.new_zeros((1, embeddings.shape[1]))))
    shifted_labels = torch.cat((labels[1:], labels.new_zeros(1)))
    shifted_loss_mask = torch.cat((loss_mask[1:], loss_mask.new_zeros(1)))
    return ShiftedMTPInputs(
        torch.where(next_input_valid.unsqueeze(1), shifted_embeddings, torch.zeros_like(shifted_embeddings)),
        torch.where(next_input_valid, shifted_labels, torch.zeros_like(shifted_labels)),
        torch.where(next_input_valid, shifted_loss_mask, torch.zeros_like(shifted_loss_mask)),
        next_input_valid,
    )
