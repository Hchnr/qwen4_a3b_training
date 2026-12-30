"""Inspect synthetic FP32 QK differences against a conditional dot-product bound."""
import json
import torch

torch.manual_seed(777)
q = torch.randn(7, 2, 2, 8)
k = torch.randn(13, 2, 8)
ids = torch.randint(0, 13, (7, 11))  # Includes repeated and out-of-order keys.
original = torch.einsum('cghd,ctgd->cght', q, k[ids])
shared = torch.einsum('cghd,tgd->cght', q, k).gather(
    3, ids[:, None, None, :].expand(-1, 2, 2, -1))
absolute = (original.double() - shared.double()).abs()
sum_abs = torch.einsum('cghd,ctgd->cght', q.double().abs(), k[ids].double().abs())
unit = 2 ** -24
gamma = 8 * unit / (1 - 8 * unit)
bound = 2 * gamma * sum_abs
print(json.dumps({'kind': 'synthetic_cpu_fp32_dot_bound', 'dimension': 8,
    'gamma_d': gamma, 'absolute_difference_max': absolute.max().item(),
    'different_elements': int((absolute != 0).sum()),
    'max_ratio_to_conditional_bound': (absolute / bound.clamp_min(1e-300)).max().item(),
    'all_within_conditional_bound': bool((absolute <= bound).all()),
    'assumptions': 'FP32 round-to-nearest operations, no underflow/overflow, no reduced-precision multiply; not a KL or GPU bound'}))
