"""Small CPU experiment: early versus late normalization in BF16 backward.

This deliberately is not a Flash-Next, expert-routing, GPU, FSDP, or MFU
benchmark. It uses a 48-layer residual MLP with eight deterministic synthetic
microbatches. Each microbatch parameter gradient is accumulated in FP32.

The oracle evaluates the exact same quantized forward activations with FP64
backward, treating each BF16 round as a straight-through operator. That is an
idealized local linearization, not the true derivative of rounding and not the
full model's gradient. Both compared BF16 paths use the very same data, weights,
forward graph, and loss; only the scalar normalization's position changes.
"""
from __future__ import annotations

import json
import math

import torch


class RoundBF16STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.to(torch.bfloat16).to(torch.float64)

    @staticmethod
    def backward(ctx, grad):
        return grad


def inputs(seed=673):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    weights = [(torch.randn(32, 32, generator=gen) * 0.04).to(torch.bfloat16)
               for _ in range(48)]
    samples = [torch.randn(4, 32, generator=gen).to(torch.bfloat16) for _ in range(8)]
    return weights, samples


def backward(weights0, samples, mode, denominator):
    if mode not in {'early', 'late', 'fp64_ste'} or type(denominator) is not int or denominator < 1:
        raise ValueError('invalid mode or denominator')
    oracle = mode == 'fp64_ste'
    weights = [(x.to(torch.float64) if oracle else x.clone()).detach().requires_grad_() for x in weights0]
    acc = [torch.zeros_like(w, dtype=torch.float64 if oracle else torch.float32) for w in weights]
    outputs = []
    for sample in samples:
        x = sample.to(torch.float64) if oracle else sample
        for weight in weights:
            if oracle:
                z = RoundBF16STE.apply(x @ weight)
                activation = RoundBF16STE.apply(z.tanh())
                x = RoundBF16STE.apply(x + RoundBF16STE.apply(activation * 0.1))
            else:
                z = x @ weight
                x = x + z.tanh() * 0.1
        outputs.append(x.detach().to(torch.float64))
        loss = x.to(torch.float64).square().sum()
        if mode != 'late':
            loss = loss / denominator
        for total, grad in zip(acc, torch.autograd.grad(loss, weights), strict=True):
            total.add_(grad.detach().to(total.dtype))
    if mode == 'late':
        acc = [x / denominator for x in acc]
    return acc, outputs


def relative_l2(actual, reference):
    numerator = sum((a - b).double().square().sum().item() for a, b in zip(actual, reference, strict=True))
    denominator = sum(x.double().square().sum().item() for x in reference)
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator == 0:
        raise ValueError('nonfinite or zero gradient norm')
    return math.sqrt(numerator / denominator)


def experiment(denominator, seed=673):
    weights, samples = inputs(seed)
    late, late_out = backward(weights, samples, 'late', denominator)
    early, early_out = backward(weights, samples, 'early', denominator)
    oracle, oracle_out = backward(weights, samples, 'fp64_ste', denominator)
    max_diff = lambda x, y: max((a-b).abs().max().item() for a, b in zip(x, y, strict=True))
    return {'denominator': denominator,
            'early_late_relative_l2': relative_l2(early, late),
            'early_oracle_relative_l2': relative_l2(early, oracle),
            'late_oracle_relative_l2': relative_l2(late, oracle),
            'early_late_forward_max_abs': max_diff(early_out, late_out),
            'oracle_forward_max_abs': max_diff(late_out, oracle_out)}


def main():
    torch.set_num_threads(1)
    for denominator in (1024, 1264, 2048):
        print(json.dumps(experiment(denominator), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
