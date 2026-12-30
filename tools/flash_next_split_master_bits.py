"""Bit-exact finite FP32/BF16 decomposition for offline research only."""

import numpy as np
import torch


def encode(values):
    if values.dtype != np.float32 or values.ndim != 1:
        raise ValueError('requires flat FP32 input')
    raw = np.ascontiguousarray(values).view(np.uint32)
    if np.any((raw & 0x7f800000) == 0x7f800000):
        raise ValueError('nonfinite FP32 unsupported')
    lower = (raw & 0xffff).astype(np.uint16)
    upper = raw >> 16
    tie = (lower == 0x8000) & ((upper & 1) != 0)
    increment = (lower > 0x8000) | tie
    expected = ((upper + increment.astype(np.uint32)) & 0xffff).astype(np.uint16)
    rounded = torch.from_numpy(values.copy()).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    if np.any((rounded & 0x7f80) == 0x7f80):
        raise ValueError('nonfinite rounded BF16 unsupported')
    if not np.array_equal(rounded, expected):
        raise ValueError('conversion violates required round-to-nearest-even bit contract')
    return rounded, lower, np.packbits(tie.astype(np.uint8), bitorder='little'), raw.size


def decode(rounded, lower, packed_ties, size):
    if (rounded.dtype != np.uint16 or lower.dtype != np.uint16 or rounded.ndim != 1 or lower.ndim != 1
            or size != rounded.size or size != lower.size or packed_ties.dtype != np.uint8
            or packed_ties.ndim != 1 or packed_ties.size != (size + 7) // 8):
        raise ValueError('invalid split buffer')
    ties = np.unpackbits(packed_ties, bitorder='little', count=size).astype(bool)
    if np.any(ties & (lower != 0x8000)) or np.any((rounded & 0x7f80) == 0x7f80):
        raise ValueError('invalid tie metadata or nonfinite BF16')
    increment = (lower > 0x8000) | ties
    upper = (rounded.astype(np.uint32) - increment.astype(np.uint32)) & 0xffff
    if np.any((lower == 0x8000) & ((upper & 1) != ties)):
        raise ValueError('inconsistent tie metadata')
    bits = (upper << 16) | lower.astype(np.uint32)
    if np.any((bits & 0x7f800000) == 0x7f800000):
        raise ValueError('nonfinite reconstructed FP32')
    return bits.view(np.float32)
