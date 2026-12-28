"""Per-frame forward isolation metrics for exact, unpadded THD activations."""

import torch


def frame_isolation(reference, perturbed, offsets, frame_index):
    if type(reference) is not torch.Tensor or type(perturbed) is not torch.Tensor:
        raise ValueError("frame check requires ordinary tensors")
    if (reference.shape != perturbed.shape or reference.ndim < 1 or reference.device != perturbed.device
            or reference.dtype != perturbed.dtype):
        raise ValueError("frame outputs must have equal shape and device")
    if (type(offsets) is not tuple or len(offsets) < 3 or offsets[0] != 0
            or offsets[-1] != reference.shape[0]
            or any(type(x) is not int for x in offsets)
            or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError("invalid exact THD offsets")
    if type(frame_index) is not int or not 0 <= frame_index < len(offsets) - 1:
        raise ValueError("frame index out of bounds")
    if not torch.isfinite(reference).all() or not torch.isfinite(perturbed).all():
        raise RuntimeError("nonfinite frame output")
    start, end = offsets[frame_index:frame_index + 2]
    before = torch.cat((reference[:start], reference[end:]))
    after = torch.cat((perturbed[:start], perturbed[end:]))
    delta = (after.float() - before.float()).abs()
    bitwise_equal = torch.equal(before.contiguous().reshape(-1).view(torch.uint8),
                                after.contiguous().reshape(-1).view(torch.uint8))
    return {"other_frames_bitwise_equal": bitwise_equal,
            "other_frames_max_abs": float(delta.amax()) if delta.numel() else 0.0,
            "perturbed_frame_changed": not torch.equal(reference[start:end], perturbed[start:end])}
