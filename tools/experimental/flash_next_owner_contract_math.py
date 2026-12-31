"""Numerical gates for the synthetic real-TE owner contract."""
import hashlib
import json
import torch


def synthetic_mapping():
    return tuple(owner + 8 * slot for owner in range(8) for slot in range(64))


def synthetic_zero_split_mapping():
    return tuple((7 - owner) * 64 + slot for owner in range(8) for slot in range(64))


def synthetic_mapping_sha256():
    payload = {'schema': 'single-moe-ep8-owner-v1', 'identity': list(range(512)),
               'candidate': list(synthetic_mapping()), 'zero_split': list(synthetic_zero_split_mapping())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def close_enough(left, right):
    """Fixed pre-run BF16 bounds: atol .003, rtol .02, relative L2 .01."""
    if (not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor)
            or left.shape != right.shape or not bool(torch.isfinite(left).all())
            or not bool(torch.isfinite(right).all())):
        return False
    a, b = left.float(), right.float()
    if not bool(torch.allclose(a, b, atol=0.003, rtol=0.02)):
        return False
    denominator = max(float(torch.linalg.vector_norm(a).item()), 1e-20)
    return float(torch.linalg.vector_norm(a - b).item()) / denominator <= 0.01


def logical_grad_match(original, candidate, order, ep_rank):
    if (len(original) != 2 or len(candidate) != 2 or len(order) != 512
            or sorted(order) != list(range(512)) or not 0 <= ep_rank < 8):
        return False
    for old, new in zip(original, candidate, strict=True):
        if (len(old) != 8 or len(new) != 8 or any(len(group) != 64 for group in old)
                or any(len(group) != 64 for group in new)):
            return False
        for local_slot, logical in enumerate(order[ep_rank * 64:(ep_rank + 1) * 64]):
            if not close_enough(old[logical // 64][logical % 64], new[ep_rank][local_slot]):
                return False
    return True
