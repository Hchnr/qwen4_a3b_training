"""Compare native cuDNN and FA3 vision attention on balanced Action58 trace frames (one H100)."""

import argparse
import json
import os
import statistics
from collections import defaultdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from qwen_sft.megatron.vision_attention import _per_frame_attention
from qwen_sft.megatron.vision_balance import image_destinations


def trace_layouts(path, step):
    """Reconstruct the production all-to-all receive order from the eight raw rank logs."""
    ranks = []
    for rank in range(8):
        with (path / f"dp_rank_{rank:05}.jsonl").open() as stream:
            rows = [r for line in stream if (r := json.loads(line))["iteration"] == step]
        assert len(rows) == 4 and all(r["rank"] == rank for r in rows)
        assert len({r["global_id"] for r in rows}) == 4
        ranks.append(rows)

    by_total = defaultdict(dict)
    for slot, samples in enumerate(zip(*ranks, strict=True)):
        grids = [s["grid"] for s in samples]
        destinations = image_destinations(grids)
        for rank in range(len(ranks)):
            if destinations is None:
                incoming = grids[rank]
            else:
                incoming = [g for grid, dst in zip(grids, destinations, strict=True)
                            for g, target in zip(grid, dst, strict=True) if target == rank]
            lengths = tuple(h * w for t, h, w in incoming for _ in range(t))
            if lengths and max(lengths) == 1008:
                by_total[sum(lengths)].setdefault(lengths, {"rank": rank, "slot": slot, "grid": incoming})

    # Two actual frame orders with identical total rows isolate THD boundaries from tensor shape.
    for total in sorted(by_total, reverse=True):
        if len(by_total[total]) >= 2:
            return list(by_total[total].values())[:2]
    raise ValueError(f"No pair of distinct equal-row max=1008 layouts in update {step}")


def native_vision(config_path, scratch):
    from megatron.bridge.models.qwen.qwen3.modeling import model as bridge
    from megatron.core.transformer.enums import AttnBackend
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    provider = build_recipe(load_run_settings(config_path), scratch).model
    cfg = bridge.get_vision_model_config(provider.vision_config, megatron_config=provider)
    assert cfg.num_layers == 27 and not cfg.attention_dropout and not cfg.hidden_dropout
    cfg.num_layers = 1
    cfg.attention_backend = AttnBackend.fused
    cfg.deepstack_visual_indexes = []
    layer = bridge.get_vit_layer_with_transformer_engine_spec()
    layer.submodules.self_attention.module = bridge.Qwen3VLSelfAttention
    merger = bridge.PatchMergerSubmodules(
        patch_norm=bridge.TENorm, linear_fc1=bridge.TEColumnParallelLinear, linear_fc2=bridge.TERowParallelLinear,
    )
    return bridge.Qwen3VLVisionModel(
        cfg, layer, merger, pg_collection=bridge.ProcessGroupCollection.use_mpu_process_groups(),
    ).to(device="cuda", dtype=torch.bfloat16).train()


def fixture(vision, grid, fa3):
    from qwen_sft.megatron.vision_grid import _packed_frames_from_host, copy_vision_grid

    total = sum(t * h * w for t, h, w in grid)
    grid_tensor = copy_vision_grid(torch.tensor(grid), torch.device("cuda"))
    packed = _packed_frames_from_host(vision.build_packed_seq_params, grid_tensor)
    assert type(packed.max_seqlen_q) is int and packed.max_seqlen_q == packed.max_seqlen_kv == 1008
    rotary = vision.rot_pos_emb(grid_tensor).reshape(total, 1, 1, -1).repeat(1, 1, 1, 2)
    x = torch.randn(total, 1, vision.config.hidden_size, dtype=torch.bfloat16, device="cuda")
    core = vision.decoder.layers[0].self_attention.core_attention
    captured = []

    def capture(q, k, v, *args, **kwargs):
        captured.append(((q, k, v), args, kwargs))
        return torch.zeros_like(q)

    # Get the actual projected and rotated Q/K and strided V. All setup ends before timing.
    with torch.no_grad(), patch.object(core, "forward", capture):
        vision.decoder(hidden_states=x, attention_mask=None, rotary_pos_emb=rotary, packed_seq_params=packed)
    (qkv, args, kwargs), = captured
    # Keep native allocation, storage offsets and strides. Seed ordinary finite BF16
    # values for this operator comparison even if model initialization was disabled.
    with torch.no_grad():
        for tensor in qkv:
            tensor.normal_()
    qkv = tuple(t.detach().requires_grad_() for t in qkv)
    assert all(t.shape == (total, 16, 72) and t.dtype == torch.bfloat16 for t in qkv)

    def run(fn):
        return fn(*qkv, *args, **kwargs).reshape(total, 16, 72)

    return qkv, {"cudnn": partial(run, core), "fa3": partial(run, partial(_per_frame_attention, fa3))}


def check_value(actual, expected):
    a, b = actual.float(), expected.float()
    delta = a - b
    rel = (delta.norm() / b.norm().clamp_min(1.e-12)).item()
    maximum = delta.abs().max().item()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all() and rel <= 0.015
            and maximum <= 0.015 + 0.035 * b.abs().max().item()):
        raise AssertionError(f"FA3 error relative L2={rel:.6g}, max abs={maximum:.6g}")
    return {"relative_l2": rel, "max_abs": maximum}


def parity(qkv, calls, upstream, first):
    result = {}
    for isolated in (False, True):
        dy = upstream.clone()
        if isolated:
            dy[first:] = 0
        values = {}
        for name, fn in calls.items():
            y = fn()
            grads = torch.autograd.grad(y, qkv, dy)
            if isolated:
                assert all(g[:first].count_nonzero() and not g[first:].count_nonzero() for g in grads)
            values[name] = [y.detach(), *grads]
        result["first_frame" if isolated else "all_frames"] = {
            key: check_value(a, b) for key, a, b in zip(("out", "dQ", "dK", "dV"), values["fa3"],
                                                        values["cudnn"], strict=True)
        }
    return result


def bench(qkv, calls, dy, repetitions):
    # No synchronization, tensor factory, gradient zeroing, layout conversion, or parity check
    # is inserted between events. Autograd returns dQ/dK/dV instead of accumulating .grad.
    samples = defaultdict(list)
    names = tuple(calls)
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(2 * len(names) * repetitions)]
    for start, end in pairs:
        start.record()
        end.record()
    torch.cuda.synchronize()
    events = iter(pairs)
    for index in range(repetitions):
        order = names if index % 2 == 0 else reversed(names)
        for name in order:
            for backward in (False, True):
                start, end = next(events)
                with torch.set_grad_enabled(backward):
                    start.record()
                    y = calls[name]()
                    if backward:
                        grads = torch.autograd.grad(y, qkv, dy)
                    end.record()
                    if backward:
                        del grads
                    del y
                samples[name, backward].append((start, end))
    torch.cuda.synchronize()
    return {
        f"{name}/{'fwd_bwd' if backward else 'no_grad_fwd'}": [a.elapsed_time(b) for a, b in pairs]
        for (name, backward), pairs in samples.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] /
                        "configs/run/qwen35_bf16_16128_g32_core18_vision_fa3.toml")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.reps < 2 or args.warmup < 1 or (not args.preflight and int(os.environ.get("WORLD_SIZE", 1)) != 1):
        parser.error("use one process, at least one warm-up and two measured repetitions")
    from flash_attn_3.flash_attn_interface import flash_attn_varlen_func

    for name in ("fwd", "bwd"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(f"flash_attn_3::{name}", "CUDA")
    layouts = trace_layouts(args.trace_dir, args.step)
    print(json.dumps({"step": args.step, "layouts": layouts, "torch": torch.__version__,
                      "fa3_module": flash_attn_varlen_func.__module__}), flush=True)
    if args.preflight:
        return
    # Force the reference to TE/cuDNN before importing Transformer Engine/Megatron.
    os.environ.update(NVTE_FLASH_ATTN="0", NVTE_FUSED_ATTN="1", NVTE_UNFUSED_ATTN="0")
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel

    torch.cuda.set_device(0)
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.manual_seed(42)
    with TemporaryDirectory() as tmp:
        dist.init_process_group("nccl", init_method=f"file://{tmp}/pg", rank=0, world_size=1)
        try:
            parallel_state.initialize_model_parallel()
            tensor_parallel.model_parallel_cuda_manual_seed(42)
            vision = native_vision(args.config, Path(tmp))
            for item in layouts:
                qkv, calls = fixture(vision, item["grid"], flash_attn_varlen_func)
                dy = torch.randn_like(qkv[0]) * 0.03125
                torch.cuda.synchronize()
                cold = bench(qkv, calls, dy, 1)
                first = item["grid"][0][1] * item["grid"][0][2]
                errors = parity(qkv, calls, dy, first)
                bench(qkv, calls, dy, args.warmup)
                times = bench(qkv, calls, dy, args.reps)
                print(json.dumps({"rank": item["rank"], "slot": item["slot"], "qkv_strides": [t.stride() for t in qkv],
                                  "qkv_storage_offsets": [t.storage_offset() for t in qkv],
                                  "first_call_ms": cold, "parity": errors, "samples_ms": times,
                                  "median_ms": {k: statistics.median(v) for k, v in times.items()}}), flush=True)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
