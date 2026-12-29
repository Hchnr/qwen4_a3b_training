"""Gate cuDNN vision forward with Hopper FA3 backward on two recorded Action58 layouts."""

import argparse
from dataclasses import dataclass
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import random
import statistics
from unittest.mock import patch

import torch


_HEADS = 16
_HEAD_DIM = 72
_SCALE = 1 / math.sqrt(_HEAD_DIM)


@dataclass(frozen=True)
class Layout:
    lengths: tuple[int, ...]
    strides: tuple[tuple[int, ...], ...]
    storage_offsets: tuple[int, ...]

    @property
    def rows(self):
        return sum(self.lengths)

    @property
    def max_length(self):
        return max(self.lengths)


def load_layouts(path):
    with path.open() as stream:
        header = json.loads(next(stream))
        layouts = []
        for recorded, row in zip(header["layouts"], map(json.loads, stream), strict=True):
            if (recorded["rank"], recorded["slot"]) != (row["rank"], row["slot"]):
                raise ValueError("Layout and QKV metadata use different execution coordinates")
            lengths = tuple(h * w for t, h, w in recorded["grid"] for _ in range(t))
            layout = Layout(lengths, tuple(map(tuple, row["qkv_strides"])), tuple(row["qkv_storage_offsets"]))
            if (not lengths or min(lengths) <= 0
                    or layout.strides != ((1152, 72, 1), (1152, 72, 1), (3456, 216, 1))
                    or layout.storage_offsets != (0, 0, 144)):
                raise ValueError("Expected recorded contiguous rotated Q/K and interleaved V")
            layouts.append(layout)
    if (len(layouts) != 2 or layouts[0].lengths == layouts[1].lengths
            or any(item.rows != 19_480 or item.max_length != 1008 for item in layouts)):
        raise ValueError("Expected the original two Action58 frame orders")
    return layouts


def inputs_for(layout, generator):
    tensors = []
    for stride, offset in zip(layout.strides, layout.storage_offsets, strict=True):
        storage = torch.empty(layout.rows * stride[0], device="cuda", dtype=torch.bfloat16)
        tensor = storage.as_strided((layout.rows, _HEADS, _HEAD_DIM), stride, offset)
        tensor.normal_(generator=generator)
        tensors.append(tensor.requires_grad_())
    cu = torch.tensor((0, *accumulate(layout.lengths)), device="cuda", dtype=torch.int32)
    dy = torch.randn(tensors[0].shape, generator=generator, device="cuda", dtype=torch.bfloat16) * 0.03125
    return tuple(tensors), cu, dy


def call_native(dpa, qkv, cu, max_length):
    # TE's noncausal THD mask is called "padding". The offsets here have no gaps.
    return dpa(
        *qkv, qkv_format="thd", attn_mask_type="padding", cu_seqlens_q=cu, cu_seqlens_kv=cu,
        max_seqlen_q=max_length, max_seqlen_kv=max_length, pad_between_seqs=False,
    ).reshape_as(qkv[0])


def capture_native(dpa, qkv, cu, max_length):
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    original = backends._fused_attn_forward_impl
    captured = []

    def record(args):
        result = original(args)
        out, _, saved, _ = result
        actual_offsets = (args.cu_seqlens_q, args.cu_seqlens_kv, args.cu_seqlens_q_padded, args.cu_seqlens_kv_padded)
        offsets_match = all(t is not None and (t is cu or torch.equal(t, cu)) for t in actual_offsets)
        if (not args.is_training or args.dropout_p != 0 or args.attn_mask_type != "padding"
                or args.attn_bias_type != "no_bias" or args.attn_bias is not None or args.fp8
                or args.softmax_type != "vanilla" or args.softmax_offset is not None
                or args.window_size not in (None, (-1, -1)) or args.use_FAv2_bwd or args.deterministic
                or args.max_seqlen_q != max_length or args.max_seqlen_kv != max_length
                or not math.isclose(args.attn_scale, _SCALE, rel_tol=1e-7) or not offsets_match):
            raise RuntimeError("cuDNN forward does not match the packed vision attention contract")
        # Pinned TE _fused_attn_forward_impl stores softmax stats before RNG/bias metadata.
        stats = saved[-4]
        if (stats.shape != (qkv[0].size(0), _HEADS, 1) or stats.dtype != torch.float32
                or out.shape != qkv[0].shape or out.dtype != torch.bfloat16
                or any(t is None or t.shape != out.shape or t.dtype != torch.bfloat16
                       for t in (args.q, args.k, args.v))):
            raise RuntimeError("Expected cuDNN ragged BF16 output and FP32 [T,H,1] logsumexp")
        captured.append(((args.q, args.k, args.v), out, stats))
        return result

    with patch.object(backends, "_fused_attn_forward_impl", record):
        visible = call_native(dpa, qkv, cu, max_length)
    (state,) = captured
    return visible, state


def row_major_to_fa3(stats):
    return stats.squeeze(-1).transpose(0, 1).contiguous()


class _CuDNNForwardFA3Backward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, dpa, cu, max_length):
        visible, (inputs, out, stats) = capture_native(dpa, (q, k, v), cu, max_length)
        ctx.save_for_backward(*inputs, out, stats, cu)
        ctx.max_length = max_length
        return visible

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from flash_attn_3.flash_attn_interface import _flash_attn_backward

        q, k, v, out, stats, cu = ctx.saved_tensors
        lse = row_major_to_fa3(stats)
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        _flash_attn_backward(
            dy, q, k, v, out, lse, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=ctx.max_length, max_seqlen_k=ctx.max_length,
            dq=dq, dk=dk, dv=dv, softmax_scale=_SCALE, is_causal=False, deterministic=False,
        )
        return dq, dk, dv, None, None, None


def error(actual, reference, *, rel_limit=0.005):
    value, expected = actual.float(), reference.float()
    delta = value - expected
    rel = float(delta.norm() / expected.norm().clamp_min(1e-12))
    maximum = float(delta.abs().max())
    max_limit = 0.001 + 0.03 * float(expected.abs().max())
    if not (math.isfinite(rel) and math.isfinite(maximum) and rel <= rel_limit and maximum <= max_limit):
        raise AssertionError(f"rel_l2={rel:.6g} max_abs={maximum:.6g} violates {rel_limit:.6g}/{max_limit:.6g}")
    return {"relative_l2": rel, "max_abs": maximum}


def check_stats(stats, fa3_stats, inputs, layout):
    q, k, _ = inputs
    correct = row_major_to_fa3(stats)
    # Negative control uses a shape-compatible but byte-order-incompatible view.
    wrong = stats.reshape(_HEADS, layout.rows)
    maxima = dict(cudnn=0.0, fa3=0.0, wrong_reshape=0.0)
    start = 0
    for length in layout.lengths:
        end = start + length
        indices = torch.tensor((start, start + length // 2, end - 1), device=q.device)
        scores = (q[indices].float().transpose(0, 1) @ k[start:end].float().permute(1, 2, 0)) * _SCALE
        ref = scores.logsumexp(-1)
        for name, actual in (("cudnn", correct), ("fa3", fa3_stats), ("wrong_reshape", wrong)):
            maxima[name] = max(maxima[name], float((actual[:, indices] - ref).abs().max()))
        start = end
    if not (maxima["cudnn"] <= 0.005 and maxima["fa3"] <= 0.005 and maxima["wrong_reshape"] > 0.05):
        raise AssertionError(f"Unexpected FP32 LSE values or ineffective negative control: {maxima}")
    return maxima


def compare(dpa, qkv, cu, dy, layout, old_fa3, lanes):
    native_out, (kernel_qkv, raw_out, stats) = capture_native(dpa, qkv, cu, layout.max_length)
    if not all(torch.equal(a, b) for a, b in zip(kernel_qkv, qkv, strict=True)) or not torch.equal(raw_out, native_out):
        raise AssertionError("TE altered Q/K/V values or the visible attention output")
    old_out, old_stats = old_fa3(return_softmax=True)
    lse = check_stats(stats, old_stats, kernel_qkv, layout)
    all_values = {}
    for name, lane in lanes.items():
        out = lane()
        all_values[name] = (out.detach(), *torch.autograd.grad(out, qkv, dy))
    if not torch.equal(all_values["native"][0].view(torch.int16), all_values["hybrid"][0].view(torch.int16)):
        raise AssertionError("Hybrid visible output differs from the native cuDNN forward")
    metrics = {
        f"{left}_vs_{right}": {key: error(a, b) for key, a, b in zip(
            ("out", "dQ", "dK", "dV"), all_values[left], all_values[right], strict=True,
        )}
        for left, right in (("hybrid", "native"), ("hybrid", "fa3"), ("fa3", "native"))
    }
    assert torch.equal(old_out, all_values["fa3"][0])

    # Isolate the first and last frames in backward. For the first frame, also
    # check every output and gradient element against a direct FP32 reference.
    for start, end in ((0, layout.lengths[0]), (layout.rows - layout.lengths[-1], layout.rows)):
        window_grad = torch.zeros_like(dy)
        window_grad[start:end] = dy[start:end]
        q, k, v = [t[start:end].detach().float().requires_grad_() for t in qkv]
        scores = (q.transpose(0, 1) @ k.permute(1, 2, 0)) * _SCALE
        output = (scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1)
        fp32_grads = torch.autograd.grad(output, (q, k, v), dy[start:end].float())
        for name, lane in lanes.items():
            out = lane()
            grads = torch.autograd.grad(out, qkv, window_grad)
            if any(torch.count_nonzero(t[:start]) or torch.count_nonzero(t[end:]) for t in grads):
                raise AssertionError(f"{name} crosses a packed frame boundary")
            metrics[f"{name}_fp32_frame_{start}"] = {key: error(a, b) for key, a, b in zip(
                ("out", "dQ", "dK", "dV"), (out[start:end], *(t[start:end] for t in grads)),
                (output, *fp32_grads), strict=True,
            )}
    return {"sampled_lse_max_abs": lse, "parity": metrics, "native_qkv_strides": [list(t.stride()) for t in kernel_qkv]}


def benchmark(lanes, qkv, dy, warmup, reps):
    rng = random.Random(1313)
    events = {name: [] for name in lanes}
    # Recreate each native graph outside the event window. Pinned TE consumes
    # its saved backward context, so retain_graph is not a repeatable shortcut.
    pool = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(len(lanes) * reps)]
    for start, end in pool:
        start.record()
        end.record()
    torch.cuda.synchronize()
    pool = iter(pool)
    for i in range(warmup + reps):
        order = list(lanes)
        rng.shuffle(order)
        for name in order:
            out = lanes[name]()
            if i >= warmup:
                start, end = next(pool)
                start.record()
                grads = torch.autograd.grad(out, qkv, dy)
                end.record()
                events[name].append((start, end))
            else:
                grads = torch.autograd.grad(out, qkv, dy)
            del out, grads
    torch.cuda.synchronize()
    result = {}
    for key, pairs in events.items():
        samples = sorted(start.elapsed_time(end) for start, end in pairs)
        result[key] = {"median_ms": statistics.median(samples), "p95_ms": samples[math.ceil(0.95 * reps) - 1],
                       "samples_ms": samples}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts-jsonl", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    layouts = load_layouts(args.layouts_jsonl)
    if args.warmup < 1 or args.reps < 20:
        parser.error("use at least 1 warmup and 20 measured repeats")
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (9, 0)):
        raise RuntimeError("Run the single-device gate on one H100")
    os.environ.update(NVTE_FLASH_ATTN="0", NVTE_FUSED_ATTN="1", NVTE_UNFUSED_ATTN="0",
                      NVTE_FUSED_ATTN_USE_FAv2_BWD="0", NVTE_ALLOW_NONDETERMINISTIC_ALGO="1")
    from flash_attn_3.flash_attn_interface import flash_attn_varlen_func
    from transformer_engine.pytorch import DotProductAttention
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    torch.set_float32_matmul_precision("highest")
    generator = torch.Generator(device="cuda").manual_seed(614)
    dpa = DotProductAttention(_HEADS, _HEAD_DIM, attention_dropout=0.0, qkv_format="thd",
                              attn_mask_type="padding", attention_type="self", softmax_scale=_SCALE).train()
    print(json.dumps({"torch": torch.__version__, "te_backends": backends.__file__,
                      "flash_attn_module": flash_attn_varlen_func.__module__}), flush=True)
    passed = []
    for layout in layouts:
        qkv, cu, dy = inputs_for(layout, generator)

        def fa3(return_softmax=False):
            return flash_attn_varlen_func(
                *qkv, cu, cu, max_seqlen_q=layout.max_length, max_seqlen_k=layout.max_length,
                softmax_scale=_SCALE, causal=False, return_attn_probs=return_softmax,
            )

        lanes = {"native": lambda: call_native(dpa, qkv, cu, layout.max_length),
                 "hybrid": lambda: _CuDNNForwardFA3Backward.apply(*qkv, dpa, cu, layout.max_length),
                 "fa3": fa3}
        parity = compare(dpa, qkv, cu, dy, layout, fa3, lanes)
        timing = benchmark(lanes, qkv, dy, args.warmup, args.reps)
        native, hybrid = timing["native"], timing["hybrid"]
        promote = (native["median_ms"] - hybrid["median_ms"] >= 0.75
                   and hybrid["median_ms"] <= 1.45 and hybrid["p95_ms"] <= native["p95_ms"])
        passed.append(promote)
        print(json.dumps({"lengths": layout.lengths, **parity, "backward": timing, "promote": promote}), flush=True)
    print(json.dumps({"correctness": "pass", "promote": all(passed)}), flush=True)


if __name__ == "__main__":
    main()
