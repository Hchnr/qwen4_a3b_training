"""Compare the pinned native GDN and FlashQLA on Qwen3.5 BF16 packed inputs."""

import argparse
import json
import statistics
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmark_vision_fa3 import bench


def comparison_calls(reference, flashqla, inputs, offsets, *, include_auto_cp=True):
    q, k, v, g, beta = inputs
    repeats = v.size(2) // q.size(2)

    def cudnn():
        # The current TE path expands Q and K before calling cuDNN. Keep the
        # compact buffers as the gradient inputs for both backends.
        return reference(q.repeat_interleave(repeats, dim=2), k.repeat_interleave(repeats, dim=2),
                         v, g, beta, cu_seqlens=offsets)[0]

    grouped = partial(flashqla, *inputs, cu_seqlens=offsets, is_train=True)
    calls = {"cudnn": cudnn, "flashqla_no_cp": lambda: grouped(auto_cp=False)[0]}
    if include_auto_cp:
        calls["flashqla_auto"] = lambda: grouped()[0]
    return calls


def packed_layouts(path, iteration):
    with path.open() as stream:
        rows = [row for line in stream if (row := json.loads(line))["iteration"] == iteration]
    if len(rows) != 4 or any(row["physical_sequence_length"] != 16128 for row in rows):
        raise ValueError("Expected the four native packs for one 16,128-token training step")
    layouts = tuple(dict.fromkeys(tuple(row["segment_lengths"]) for row in rows))
    if len(layouts) < 2 or any(sum(lengths) != 16128 or min(lengths) <= 0 for lengths in layouts):
        raise ValueError("Expected distinct positive segment layouts covering the physical sequence")
    return layouts[:2]


def check_backends(calls, inputs, dy, first_segment):
    reference = calls["cudnn"]()
    expected = (reference, *torch.autograd.grad(reference, inputs, dy))
    comparison = {}
    for name, call in calls.items():
        if name == "cudnn":
            continue
        output = call()
        actual = (output, *torch.autograd.grad(output, inputs, dy, retain_graph=True))
        errors = {}
        for field, new, old in zip(("y", "dq", "dk", "dv", "dg", "dbeta"), actual, expected, strict=True):
            new, old = new.float(), old.float()
            error = ((new - old).norm() / old.norm().clamp_min(1e-12)).item()
            assert error < 0.02, (name, field, error)
            errors[field] = error
        isolated_dy = torch.zeros_like(dy)
        isolated_dy[:, :first_segment].copy_(dy[:, :first_segment])
        for grad in torch.autograd.grad(output, inputs, isolated_dy):
            assert grad[:, :first_segment].count_nonzero().item(), name
            assert grad[:, first_segment:].count_nonzero().item() == 0, name
        comparison[name] = errors
    return comparison


def peak_temporary_bytes(call, inputs, dy):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = call()
    grads = torch.autograd.grad(output, inputs, dy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output, grads
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--no-auto-cp", action="store_true", help="compare only the single-context kernel")
    parser.add_argument("--preflight", action="store_true", help="validate the real packed layouts without CUDA")
    args = parser.parse_args()
    if args.reps < 2:
        parser.error("measure at least two repetitions")

    layouts = packed_layouts(args.trace, args.step)
    print(json.dumps({"step": args.step, "layouts": layouts, "torch": torch.__version__,
                      "qk_heads": 16, "value_heads": 32, "head_dim": 128,
                      "include_auto_cp": not args.no_auto_cp,
                      "cudnn_includes_qk_expansion": True}), flush=True)
    if args.preflight:
        return

    from flash_qla import chunk_gated_delta_rule
    from megatron.core.extensions.transformer_engine import TEGatedDeltaNetAttention

    assert torch.cuda.get_device_capability() == (9, 0), "requires an H100"
    torch.manual_seed(35)
    qk_shape = (1, 16128, 16, 128)
    value_shape = (1, 16128, 32, 128)
    q, k = (F.normalize(torch.randn(qk_shape, device="cuda"), dim=-1).bfloat16().requires_grad_() for _ in range(2))
    v = torch.randn(value_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    decay = torch.tensor([0.02] * 8 + [0.5] * 24, device="cuda")
    log_gate = (-F.softplus(torch.randn(value_shape[:3], device="cuda")) * decay).requires_grad_()
    beta = torch.randn(value_shape[:3], device="cuda").sigmoid().requires_grad_()
    inputs = q, k, v, log_gate, beta
    dy = torch.randn_like(v) * 0.125
    reference = TEGatedDeltaNetAttention(32, 128, 128, layer_number=1).train()

    for lengths in layouts:
        counts = torch.tensor((0, *lengths), dtype=torch.int32, device="cpu")
        offsets = counts.cumsum(0, dtype=torch.int32).to("cuda")
        calls = comparison_calls(reference, chunk_gated_delta_rule, inputs, offsets,
                                 include_auto_cp=not args.no_auto_cp)
        errors = check_backends(calls, inputs, dy, lengths[0])
        bench(inputs, calls, dy, 4)
        timings = bench(inputs, calls, dy, args.reps)
        peak = {name: peak_temporary_bytes(call, inputs, dy) for name, call in calls.items()}
        print(json.dumps({"lengths": lengths, "relative_l2": errors, "samples_ms": timings,
                          "median_ms": {name: statistics.median(values) for name, values in timings.items()},
                          "torch_peak_temporary_bytes": peak}), flush=True)


if __name__ == "__main__":
    main()
