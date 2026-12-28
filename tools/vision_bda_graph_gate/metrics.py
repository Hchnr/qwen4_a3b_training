"""Per-tensor finite and error metrics; these do not assign pass/fail."""

import torch


def local_tensor(value):
    """Materialize only the rank-local GPU shard of a DTensor/async tensor."""
    from torch.distributed.tensor import DTensor
    from torch.distributed._functional_collectives import AsyncCollectiveTensor

    if isinstance(value, DTensor):
        value = value.to_local()
    if isinstance(value, AsyncCollectiveTensor):
        value = value.wait()
    if not isinstance(value, torch.Tensor):
        raise TypeError("expected a tensor or rank-local DTensor shard")
    return value


def _nonfinite_counts(tensor):
    return {
        "nan": int(torch.isnan(tensor).sum().item()),
        "posinf": int(torch.isposinf(tensor).sum().item()),
        "neginf": int(torch.isneginf(tensor).sum().item()),
    }


def compare_tensor(reference, actual):
    """Compute errors without thresholds and without copying tensors to CPU."""
    reference = local_tensor(reference).detach()
    actual = local_tensor(actual).detach()
    if reference.shape != actual.shape:
        raise ValueError("comparison tensors must have equal local shapes")
    ref = reference.float()
    val = actual.float()
    ref_nf = _nonfinite_counts(ref)
    val_nf = _nonfinite_counts(val)
    result = {
        "shape": list(reference.shape),
        "numel": reference.numel(),
        "reference_dtype": str(reference.dtype),
        "actual_dtype": str(actual.dtype),
        "reference_nonfinite": ref_nf,
        "actual_nonfinite": val_nf,
        "max_abs": None,
        "relative_l2": None,
        "reference_l2": None,
        "error_l2": None,
        "zero_reference": False,
    }
    if any(ref_nf.values()) or any(val_nf.values()):
        return result
    if not reference.numel():
        result.update(max_abs=0.0, relative_l2=0.0, reference_l2=0.0, error_l2=0.0, zero_reference=True)
        return result
    difference = val - ref
    reference_l2 = float(torch.linalg.vector_norm(ref, dtype=torch.float64).item())
    error_l2 = float(torch.linalg.vector_norm(difference, dtype=torch.float64).item())
    result.update(
        max_abs=float(difference.abs().amax().item()),
        reference_l2=reference_l2,
        error_l2=error_l2,
        relative_l2=(error_l2 / reference_l2 if reference_l2 else (0.0 if error_l2 == 0 else None)),
        zero_reference=(reference_l2 == 0),
    )
    return result
