"""Check and time the two GDN convolution backends on actual packed layouts."""

import argparse
import json
import statistics
from functools import partial
from pathlib import Path

import torch

from qwen_sft.megatron.gdn_conv import _packed_conv
from qwen_sft.megatron.packing import action58_packed_seq_params


def reject_fallback(**kwargs):
    raise AssertionError("The SM90 convolution rejected the native GDN input layout")


def measure(calls, inputs, dy, repetitions):
    samples = {f"{name}/{mode}": [] for name in calls for mode in ("fwd", "fwd_bwd")}
    for repeat in range(repetitions):
        names = tuple(calls) if repeat % 2 == 0 else tuple(reversed(calls))
        for name in names:
            for backward in (False, True):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                # Allocate the event handles outside the timed region.
                start.record()
                end.record()
                with torch.set_grad_enabled(backward):
                    start.record()
                    y, _ = calls[name]()
                    if backward:
                        grads = torch.autograd.grad(y, inputs, dy)
                    end.record()
                    if backward:
                        del grads
                    del y
                key = f"{name}/{'fwd_bwd' if backward else 'fwd'}"
                samples[key].append((start, end))
    torch.cuda.synchronize()
    return {key: [start.elapsed_time(end) for start, end in events] for key, events in samples.items()}


def compare(calls, inputs, dy, first_segment):
    ref, _ = calls["fla"]()
    actual, _ = calls["cuda"]()
    reference = (ref, *torch.autograd.grad(ref, inputs, dy))
    candidate = (actual, *torch.autograd.grad(actual, inputs, dy, retain_graph=True))
    relative = {}
    for name, lhs, rhs in zip(("y", "dx", "dw"), candidate, reference, strict=True):
        lhs, rhs = lhs.float(), rhs.float()
        torch.testing.assert_close(lhs, rhs, rtol=0.04, atol=0.03)
        error = ((lhs - rhs).norm() / rhs.norm().clamp_min(1e-12)).item()
        assert error < 0.012, (name, error)
        relative[name] = error
    single_document_dy = torch.zeros_like(dy)
    single_document_dy[:, :first_segment].copy_(dy[:, :first_segment])
    dx, = torch.autograd.grad(actual, (inputs[0],), single_document_dy)
    assert dx[:, :first_segment].count_nonzero().item()
    assert dx[:, first_segment:].count_nonzero().item() == 0
    return relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--reps", type=int, default=16)
    args = parser.parse_args()

    from causal_conv1d import causal_conv1d_fn
    from megatron.core.ssm.gated_delta_net import gdn

    assert torch.cuda.get_device_capability() == (9, 0) and args.reps > 1
    torch.manual_seed(35)
    with args.trace.open() as stream:
        rows = [row for line in stream if (row := json.loads(line))["iteration"] == args.step]
    assert len(rows) == 4 and all(row["physical_sequence_length"] == 16128 for row in rows)
    # The first 8192 channels are the QKV view of the native 12,352-wide projection.
    shape = (1, 16128, 8192)
    x = (torch.randn(1, 16128, 12352, dtype=torch.bfloat16, device="cuda")[:, :, :8192]
         .detach().requires_grad_())
    w = (0.12 * torch.randn(8192, 4, dtype=torch.bfloat16, device="cuda")).requires_grad_()
    dy = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.125
    ids = torch.empty(shape[:2], dtype=torch.int64, device="cuda")

    layouts = list(dict.fromkeys(tuple(row["segment_lengths"]) for row in rows))
    assert len(layouts) >= 2
    for segments in layouts[:2]:
        packed = action58_packed_seq_params(ids, segments, retain_host_offsets=True)
        options = dict(x=x, weight=w, cu_seqlens=packed.cu_seqlens_q, activation="silu")
        calls = {
            "fla": partial(gdn.causal_conv1d, **options),
            "cuda": partial(_packed_conv, reject_fallback, causal_conv1d_fn, **options),
        }
        relative = compare(calls, (x, w), dy, segments[0])
        measure(calls, (x, w), dy, 4)
        times = measure(calls, (x, w), dy, args.reps)
        print(json.dumps({"segments": segments, "x_stride": x.stride(), "relative_l2": relative,
                          "median_ms": {key: statistics.median(vals) for key, vals in times.items()},
                          "samples_ms": times}), flush=True)


if __name__ == "__main__":
    main()
