"""NCCL GA4 numeric gate: real Qwen3.5 vision layers, pack pixels, FSDP2 unit/stack.

Run on an exclusive node with torchrun --standalone --nproc-per-node=2; no FP8.
This is a three-layer visual-subgraph test, not full-model or convergence proof.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from weights import load_layer_weights


def _load_pack(settings, trace, contract_file):
    spec = importlib.util.spec_from_file_location("compact_padding_contract", contract_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    record = module._trace_record(trace)
    original, _ = module._load_real_pack(settings, record)
    return original


def _extract_images(pixel_values, grid_thw):
    """Select actual complete encoded images; never take a partial frame."""
    images = []
    start = 0
    for grid in grid_thw.tolist():
        count = int(grid[0]) * int(grid[1]) * int(grid[2])
        if count <= 0 or start + count > len(pixel_values):
            raise ValueError("invalid grid or incomplete pixel values")
        images.append((pixel_values[start:start + count].contiguous(), torch.tensor([grid], dtype=torch.long)))
        start += count
    if start != len(pixel_values) or len(images) < 2:
        raise ValueError("expected >=2 complete original images and matching pixel count")
    return images[0], images[-1]


def _check(name, actual, expected, rel_l2=0.015, abs_floor=1e-8):
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError(f"{name}: shape or finite mismatch")
    a, b = actual.float(), expected.float()
    error = (a - b).norm().item()
    scale = b.norm().item()
    ratio = error / max(scale, 1e-30)
    if error > rel_l2 * scale + abs_floor * b.numel() ** 0.5:
        raise AssertionError(f"{name}: relative_l2={ratio} norm={scale} error={error}")
    return ratio


def _build_vision(provider, weights):
    from megatron.bridge.models.qwen.qwen3.modeling import model as bridge
    cfg = bridge.get_vision_model_config(provider.vision_config, megatron_config=provider)
    if (cfg.num_layers, cfg.cuda_graph_impl, cfg.recompute_granularity,
        cfg.recompute_method, cfg.recompute_num_layers, cfg.hidden_dropout,
        cfg.attention_dropout) != (27, "none", "full", "uniform", 1, 0, 0):
        raise ValueError("unexpected production vision configuration")
    cfg.num_layers = len(weights)
    cfg.deepstack_visual_indexes = []
    layer_spec = bridge.get_vit_layer_with_transformer_engine_spec()
    layer_spec.submodules.self_attention.module = bridge.Qwen3VLSelfAttention
    merger = bridge.PatchMergerSubmodules(patch_norm=bridge.TENorm,
        linear_fc1=bridge.TEColumnParallelLinear, linear_fc2=bridge.TERowParallelLinear)
    model = bridge.Qwen3VLVisionModel(cfg, layer_spec, merger,
        pg_collection=bridge.ProcessGroupCollection.use_mpu_process_groups())
    model.to(device="cuda", dtype=torch.bfloat16).train()
    with torch.no_grad():
        for layer, state in zip(model.decoder.layers, weights, strict=True):
            parameters = dict(layer.named_parameters())
            if parameters.keys() != state.keys():
                raise ValueError("vision layer checkpoint keys do not match model")
            for name, value in state.items():
                parameters[name].copy_(value)
    return model


def _make_model(provider, weights):
    from torch import nn

    class Stage(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = _build_vision(provider, weights)
            self.language_model = nn.Module()
            self.language_model.decoder = nn.Module()
            self.language_model.decoder.layers = nn.ModuleList()
            self.language_model.output_layer = nn.Identity()

        def forward(self, pixels, grid):
            return self.vision_model(pixels, grid)

    return Stage().train()


def _run(rank, provider, weights, images, use_stack, updates):
    import torch.distributed as dist
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from torch.distributed.fsdp import FSDPModule
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule

    torch.manual_seed(3201)
    torch.cuda.manual_seed(3201)
    stage = _make_model(provider, weights)
    ddp = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
    cfg = SimpleNamespace(transformer_impl="transformer_engine", recompute_granularity="full")
    with _torch_fsdp2_dense_schedule(forward_prefetch=False, accumulate_layers=0,
                                    accumulate_vision=True, vision_stack=use_stack):
        wrapper = native.TorchFullyShardedDataParallel(cfg, ddp, stage, process_group=dist.group.WORLD)
    owners = [stage.vision_model.decoder] if use_stack else list(stage.vision_model.decoder.layers)
    assert all(isinstance(owner, FSDPModule) for owner in owners)
    optimizer = torch.optim.AdamW(stage.parameters(), lr=1e-5, foreach=False)
    outcomes = {}
    for update in range(updates):
        optimizer.zero_grad(set_to_none=True)
        for slot in range(4):
            cpu_pixels, cpu_grid = images[(slot + rank) % len(images)]
            pixels = cpu_pixels.to(device="cuda", dtype=torch.bfloat16).detach().requires_grad_()
            grid = cpu_grid.to(device="cuda")
            output, deep = wrapper(pixels, grid)
            assert not deep and output.numel() and torch.isfinite(output).all()
            loss = output.float().square().mean() / 4
            loss.backward()
            outcomes[f"{update}/{slot}/output"] = output.detach().cpu()
            outcomes[f"{update}/{slot}/input_grad"] = pixels.grad.detach().cpu()
            for unit in owners:
                group, = unit._get_fsdp_state()._fsdp_param_groups
                if group.is_unsharded != (slot < 3):
                    raise AssertionError("incorrect retained vision parameters across GA4")
        for name, p in stage.named_parameters():
            if p.grad is None:
                raise AssertionError(f"missing gradient for {name}")
            value = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            outcomes[f"{update}/grad/{name}"] = value.detach().cpu().clone()
        optimizer.step()
        for name, p in stage.named_parameters():
            value = p.to_local() if hasattr(p, "to_local") else p
            outcomes[f"{update}/weight/{name}"] = value.detach().cpu().clone()
    del optimizer, wrapper, stage
    torch.cuda.synchronize()
    dist.barrier()
    return outcomes


def run(args):
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator, destroy_num_microbatches_calculator
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    rank, local_rank, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != 2:
        raise ValueError("this gate requires exactly two ranks")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    parallel_state.initialize_model_parallel()
    init_num_microbatches_calculator(rank, global_batch_size=8, micro_batch_size=1, data_parallel_size=2)
    tensor_parallel.model_parallel_cuda_manual_seed(3201)
    try:
        settings = load_run_settings(args.config)
        provider = build_recipe(settings, Path(args.scratch)).model
        pack = _load_pack(settings, args.trace, args.contract_file)
        images = _extract_images(pack.pixel_values, pack.image_grid_thw)
        weights = [load_layer_weights(args.checkpoint, i) for i in range(args.layers)]
        ref = _run(rank, provider, weights, images, False, args.updates)
        actual = _run(rank, provider, weights, images, True, args.updates)
        if actual.keys() != ref.keys():
            raise AssertionError("result keys differ")
        errors = {name: _check(name, actual[name], value) for name, value in ref.items()}
        print(json.dumps({"rank": rank, "updates": args.updates, "layers": args.layers,
                          "compared_tensors": len(errors), "max_relative_l2": max(errors.values())}), flush=True)
        dist.barrier()
    finally:
        destroy_num_microbatches_calculator()
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--contract-file", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.layers <= 27 or args.updates < 2:
        parser.error("choose 1-27 layers and at least two optimizer updates")
    if args.preflight:
        weights = [load_layer_weights(args.checkpoint, i) for i in range(args.layers)]
        assert all(len(w) == 12 and all(v.dtype == torch.bfloat16 and torch.isfinite(v).all() for v in w.values()) for w in weights)
        print(json.dumps({"layers": len(weights), "weights": [len(w) for w in weights]}), flush=True)
        return
    run(args)
    print("PASS: native Qwen3.5 vision BF16 FSDP2 per-layer versus stack GA4", flush=True)


if __name__ == "__main__":
    main()
