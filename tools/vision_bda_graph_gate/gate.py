"""Compare native vision layer 0 with and without Inductor CUDA Graphs on one GPU."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from weights import load_layer_weights


BASE = Path(os.environ.get("QWEN35_BENCH_BASE", Path(__file__).resolve().parent.parent))
CONFIG = "qwen35_bf16_16128_g32_balance_fixed_vision_cudagraph.toml"


def frame_grids():
    trace = BASE / "master-profile-16k-balance-grid-resident-rank0-analysis/trace.jsonl"
    with trace.open() as stream:
        row = json.loads(next(stream))
    assert row["rank"] == row["global_id"] == 0
    first = row["grid"][:3]
    second = row["grid"][2:5]
    sizes = [[math.prod(frame) for frame in grid] for grid in (first, second)]
    assert sizes == [[952, 960, 1008], [1008, 952, 960]]
    return (first, second), sizes


def native_vision(provider, weights):
    from megatron.bridge.models.qwen.qwen3.modeling import model as bridge

    config = bridge.get_vision_model_config(provider.vision_config, megatron_config=provider)
    assert (config.num_layers, config.cuda_graph_impl, config.recompute_granularity,
            config.recompute_method, config.recompute_num_layers) == (27, "none", "full", "uniform", 1)
    assert not config.hidden_dropout and not config.attention_dropout
    config.num_layers = 1
    config.deepstack_visual_indexes = []
    spec = bridge.get_vit_layer_with_transformer_engine_spec()
    spec.submodules.self_attention.module = bridge.Qwen3VLSelfAttention
    merger = bridge.PatchMergerSubmodules(
        patch_norm=bridge.TENorm, linear_fc1=bridge.TEColumnParallelLinear, linear_fc2=bridge.TERowParallelLinear,
    )
    model = bridge.Qwen3VLVisionModel(config, spec, merger, pg_collection=bridge.ProcessGroupCollection.use_mpu_process_groups())
    model.to(device="cuda", dtype=torch.bfloat16).train()
    layer, = model.decoder.layers
    params = dict(layer.named_parameters())
    assert params.keys() == weights.keys(), (params.keys() - weights.keys(), weights.keys() - params.keys())
    with torch.no_grad():
        for name, param in params.items():
            assert param.shape == weights[name].shape and param.dtype == weights[name].dtype
            param.copy_(weights[name])
    return model


def forward_backward(model, data, grad, grid, expected_sizes):
    from qwen_sft.megatron.vision_grid import _packed_frames_from_host, copy_vision_grid

    model.zero_grad(set_to_none=True)
    device_grid = copy_vision_grid(torch.tensor(grid), data.device)
    packed = _packed_frames_from_host(model.build_packed_seq_params, device_grid)
    offsets = [0, *torch.tensor(expected_sizes).cumsum(0).tolist()]
    assert packed.qkv_format == "thd" and packed.cu_seqlens_q.tolist() == packed.cu_seqlens_kv.tolist() == offsets
    rotary = model.rot_pos_emb(device_grid).reshape(data.shape[0], 1, 1, -1).repeat(1, 1, 1, 2)
    x = data.detach().clone().requires_grad_()
    y, deep = model.decoder(hidden_states=x, attention_mask=None, rotary_pos_emb=rotary, packed_seq_params=packed)
    assert not deep
    y.backward(grad)
    params = dict(model.decoder.layers[0].named_parameters())
    assert all(p.grad is not None for p in params.values())
    return {"output": y.detach().cpu(), "input_grad": x.grad.detach().cpu(),
            **{name: param.grad.detach().cpu() for name, param in params.items()}}


def compare(actual, expected):
    assert actual.keys() == expected.keys()
    result = {}
    for name, ref in expected.items():
        a, b = actual[name].float(), ref.float()
        assert a.isfinite().all() and b.isfinite().all() and b.count_nonzero(), name
        error = a - b
        max_abs = error.abs().amax().item()
        rel_l2 = (error.norm() / b.norm().clamp_min(1e-12)).item()
        result[name] = [round(max_abs, 7), round(rel_l2, 7)]
        if max_abs > 0.01 + 0.02 * b.abs().amax().item() or rel_l2 > 0.015:
            raise AssertionError(f"{name} max_abs={max_abs} rel_l2={rel_l2}")
    return result


def delta_diagnostics(actual, expected):
    """Summarize quantized-update disagreements without changing gate limits."""
    if actual.shape != expected.shape:
        raise ValueError("update delta shapes must match")
    actual, expected = actual.float(), expected.float()
    difference = actual - expected
    return {
        "elements": expected.numel(),
        "different": int(torch.count_nonzero(difference)),
        "expected_zero_actual_nonzero": int(torch.count_nonzero((expected == 0) & (actual != 0))),
        "expected_nonzero_actual_zero": int(torch.count_nonzero((expected != 0) & (actual == 0))),
        "expected_delta_l2": float(expected.norm()),
        "difference_l2": float(difference.norm()),
        "max_abs_difference": float(difference.abs().amax()) if difference.numel() else 0.0,
    }


def run(args, weights, grids, sizes):
    from megatron.core import parallel_state, tensor_parallel
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.compile import compile_model, megatron_compiler_boundaries
    from qwen_sft.megatron.recipe import build_recipe
    from torch._inductor.cudagraph_trees import CUDAGraphTreeManager

    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Launch this isolated one-GPU gate with plain python")
    with TemporaryDirectory() as tmp:
        torch.cuda.set_device(0)
        dist.init_process_group("nccl", init_method=f"file://{tmp}/pg", rank=0, world_size=1)
        try:
            parallel_state.initialize_model_parallel()
            tensor_parallel.model_parallel_cuda_manual_seed(1234)
            s = load_run_settings(args.config)
            provider = build_recipe(s, Path(tmp)).model
            reference, trial = [native_vision(provider, weights) for _ in range(2)]
            replay_calls = Counter()
            original_execute = CUDAGraphTreeManager.execute_node
            phase = ""

            def execute(manager, node, inputs):
                result = original_execute(manager, node, inputs)
                replay_calls[phase] += 1
                return result

            with (
                megatron_compiler_boundaries(qwen4=False, torch_fsdp2=True, qwen35_bf16=True, vision_layer_cudagraphs=True),
                patch.object(CUDAGraphTreeManager, "execute_node", execute),
            ):
                for capture, model in ((False, reference), (True, trial)):
                    stage = SimpleNamespace(language_model=torch.nn.Identity(), vision_model=model)
                    compile_model([stage], dynamic=False, vision=True, vision_units=True, vision_layer_cudagraphs=capture)
                total = sum(sizes[0])
                x = torch.randn(total, 1, reference.config.hidden_size, dtype=torch.bfloat16, device="cuda")
                upstream = torch.randn_like(x) * 0.03125
                upstream[sizes[0][0]:] = 0
                for step in range(8):
                    layout = step % 2
                    phase = f"reference_{step}"
                    expected = forward_backward(reference, x, upstream, grids[layout], sizes[layout])
                    phase = f"trial_{step}"
                    actual = forward_backward(trial, x, upstream, grids[layout], sizes[layout])
                    errors = compare(actual, expected)
                    for output in (expected, actual):
                        dx = output["input_grad"]
                        first_frame_end = sizes[layout][0]
                        assert not dx[first_frame_end:].count_nonzero(), "loss leaked outside the first THD frame"
                        assert dx[0:sizes[0][0]].count_nonzero()
                        if layout == 1:
                            assert dx[sizes[0][0]:first_frame_end].count_nonzero(), "stale first frame boundary"
                    if step == 3:
                        with torch.no_grad():
                            for name, param in reference.decoder.layers[0].named_parameters():
                                updated = param.float().add_(expected[name].to(param.device).float(), alpha=-0.01).to(param.dtype)
                                param.copy_(updated)
                                dict(trial.decoder.layers[0].named_parameters())[name].copy_(updated)
                    print(json.dumps({"iteration": step, "frame_lengths": sizes[layout], "max_abs_and_rel_l2": errors,
                                      "replayed_partitions": replay_calls[phase]}), flush=True)
                if not all(replay_calls[f"trial_{step}"] > 0 for step in (6, 7)):
                    raise RuntimeError("Numerics passed, but both frame layouts must execute a recorded CUDA Graph after warmup")
                assert not any(replay_calls[f"reference_{step}"] for step in range(8))
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE / "work/configs/run" / CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=BASE / "init-recovered/iter_0000000")
    parser.add_argument("--preflight", action="store_true", help="Validate real CPU weights and real frame fixtures only")
    args = parser.parse_args()
    weights = load_layer_weights(args.checkpoint, 0)
    grids, sizes = frame_grids()
    print(json.dumps({"checkpoint": str(args.checkpoint), "weight_count": len(weights), "frame_lengths": sizes}), flush=True)
    if not args.preflight:
        run(args, weights, grids, sizes)
        print("PASS: native layer 0 THD output, dx, dW, frame isolation and CUDA Graph replay", flush=True)
