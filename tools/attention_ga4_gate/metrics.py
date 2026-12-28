"""Per-tensor diagnostic statistics; no acceptance tolerance is imposed."""

import math

import torch


def reconstruct_fp32_master(param, remainder):
    """Reconstruct TE d05e4b8's BF16 high word plus signed low word."""
    if (param.dtype != torch.bfloat16 or remainder.dtype != torch.int16
            or param.shape != remainder.shape or param.device != remainder.device):
        raise ValueError("expected colocated BF16 parameter and same-shaped int16 remainder")
    high = param.contiguous().view(torch.int16).to(torch.int32) - (remainder < 0).to(torch.int32)
    low = remainder.to(torch.int32).bitwise_and(0xFFFF)
    return (high.bitwise_left_shift(16).bitwise_or(low)).view(torch.float32)


def _ordered_bf16(tensor):
    bits = tensor.contiguous().view(torch.int16).to(torch.int32).bitwise_and(0xFFFF)
    # Adjacent numerical BF16 values map to adjacent integers, including
    # negative values; positive and negative zero both map to 0x8000.
    return torch.where(bits.bitwise_and(0x8000) != 0,
                       0x8000 - bits.bitwise_and(0x7FFF), 0x8000 + bits)


def tensor_statistics(actual, reference):
    if not isinstance(actual, torch.Tensor) or not isinstance(reference, torch.Tensor):
        raise TypeError("both compared values must be tensors")
    if actual.shape != reference.shape or actual.dtype != reference.dtype or not actual.numel():
        raise ValueError("nonempty tensors must have identical shape and dtype")
    result = {"shape": list(actual.shape), "dtype": str(actual.dtype), "elements": actual.numel()}
    result["different_values"] = int(torch.count_nonzero(actual != reference))
    if actual.is_floating_point():
        result["nonfinite_actual"] = int(torch.count_nonzero(~torch.isfinite(actual)))
        result["nonfinite_reference"] = int(torch.count_nonzero(~torch.isfinite(reference)))
        if result["nonfinite_actual"] or result["nonfinite_reference"]:
            return result
        if actual.dtype == torch.bfloat16:
            bits_actual = actual.contiguous().view(torch.int16)
            bits_reference = reference.contiguous().view(torch.int16)
            result["different_bits"] = int(torch.count_nonzero(bits_actual != bits_reference))
            result["max_bf16_ulp"] = int((_ordered_bf16(actual) - _ordered_bf16(reference)).abs().max())
        elif actual.dtype == torch.float32:
            result["different_bits"] = int(torch.count_nonzero(
                actual.contiguous().view(torch.int32) != reference.contiguous().view(torch.int32)))
        af, bf = actual.float(), reference.float()
        error = af - bf
        result["max_abs"] = float(error.abs().max())
        denominator = float(torch.linalg.vector_norm(bf))
        numerator = float(torch.linalg.vector_norm(error))
        result["relative_l2"] = numerator / denominator if denominator else (0.0 if numerator == 0 else None)
        if not math.isfinite(result["max_abs"]) or (result["relative_l2"] is not None
                                                   and not math.isfinite(result["relative_l2"])):
            raise ValueError("difference statistics are nonfinite")
    else:
        # Remainder words are bit encodings, not numerical FP32 values.
        result["different_bits"] = result["different_values"]
    return result
