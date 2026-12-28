"""Three adjacent native Qwen3.5 THD vision blocks, two frame layouts, GA4, independent A/B updates."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from gate import BASE, CONFIG, compare, delta_diagnostics, frame_grids
from weights import load_layer_weights


def make_model(provider, weights):
    from megatron.bridge.models.qwen.qwen3.modeling import model as b

    cfg = b.get_vision_model_config(provider.vision_config, megatron_config=provider)
    assert (cfg.num_layers, cfg.cuda_graph_impl, cfg.recompute_granularity, cfg.recompute_method,
            cfg.recompute_num_layers, cfg.hidden_dropout, cfg.attention_dropout) == (27, "none", "full", "uniform", 1, 0, 0)
    cfg.num_layers = len(weights)
    cfg.deepstack_visual_indexes = []
    spec = b.get_vit_layer_with_transformer_engine_spec()
    spec.submodules.self_attention.module = b.Qwen3VLSelfAttention
    merger = b.PatchMergerSubmodules(patch_norm=b.TENorm, linear_fc1=b.TEColumnParallelLinear, linear_fc2=b.TERowParallelLinear)
    model = b.Qwen3VLVisionModel(cfg, spec, merger, pg_collection=b.ProcessGroupCollection.use_mpu_process_groups())
    model.to(device="cuda", dtype=torch.bfloat16).train()
    with torch.no_grad():
        for i, (layer, state) in enumerate(zip(model.decoder.layers, weights, strict=True)):
            assert layer.layer_number == i + 1
            parameters = dict(layer.named_parameters())
            assert parameters.keys() == state.keys()
            for name, value in state.items():
                assert parameters[name].shape == value.shape and parameters[name].dtype == value.dtype
                parameters[name].copy_(value)
    return model


def forward_step(data_iterator, model):
    from qwen_sft.megatron.vision_grid import _packed_frames_from_host, copy_vision_grid

    data, grid, sizes = next(data_iterator)
    g = copy_vision_grid(torch.tensor(grid), data.device)
    p = _packed_frames_from_host(model.build_packed_seq_params, g)
    assert p.qkv_format == "thd" and p.cu_seqlens_q.tolist() == p.cu_seqlens_kv.tolist() == [0, *torch.tensor(sizes).cumsum(0).tolist()]
    rotary = model.rot_pos_emb(g).reshape(data.shape[0], 1, 1, -1).repeat(1, 1, 1, 2)
    x = data.detach().clone().requires_grad_()
    y, deep = model.decoder(hidden_states=x, attention_mask=None, rotary_pos_emb=rotary, packed_seq_params=p)
    assert not deep
    return x, y


def microbatch(step, model, data, upstream, grid, sizes):
    x, y = step(iter([(data, grid, sizes)]), model)
    y.backward(upstream)
    dx = x.grad.detach().cpu()
    assert not dx[sizes[0]:].count_nonzero(), "THD gradients crossed the first frame boundary"
    assert dx[:sizes[0]].count_nonzero()
    if sizes[0] > 952:
        assert dx[952:sizes[0]].count_nonzero(), "stale THD frame boundary"
    params = dict(model.decoder.layers.named_parameters())
    assert all(p.grad is not None for p in params.values())
    return {"output": y.detach().cpu(), "input_grad": dx, **{f"grad/{n}": p.grad.detach().cpu() for n, p in params.items()}}


def update(model):
    values, changes = {}, {}
    with torch.no_grad():
        for name, p in model.decoder.layers.named_parameters():
            before = p.detach().cpu()
            # Each lane updates from its own accumulated gradients.
            p.copy_(p.float().add_(p.grad.float(), alpha=-0.01))
            after = p.detach().cpu()
            values[name] = after
            changes[name] = after.float() - before.float()
    return values, changes


def run(args, weights, grids, sizes):
    from megatron.core import parallel_state, tensor_parallel
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.compile import compile_model, megatron_compiler_boundaries, vision_cudagraph_microbatches
    from qwen_sft.megatron.recipe import build_recipe
    from torch._inductor.cudagraph_trees import CUDAGraphTreeManager

    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Launch the native three-layer gate as one process")
    with TemporaryDirectory() as tmp:
        torch.cuda.set_device(0)
        dist.init_process_group("nccl", init_method=f"file://{tmp}/pg", rank=0, world_size=1)
        try:
            parallel_state.initialize_model_parallel()
            tensor_parallel.model_parallel_cuda_manual_seed(1234)
            settings = load_run_settings(args.config)
            if settings.train.vision_bda_cudagraphs != args.bda_graph:
                raise ValueError("--bda-graph must match the supplied configuration")
            provider = build_recipe(settings, Path(tmp)).model
            reference, candidate = (make_model(provider, weights) for _ in range(2))
            candidate_forward = (forward_step if args.no_mark or args.baseline_repeat else
                                 vision_cudagraph_microbatches(forward_step, provider.transformer))
            counts = Counter()
            phase = None
            native_execute = CUDAGraphTreeManager.execute_node

            def replay(manager, node, inputs):
                result = native_execute(manager, node, inputs)
                counts[phase] += 1
                return result

            with (megatron_compiler_boundaries(qwen4=False, torch_fsdp2=True, qwen35_bf16=True,
                                                vision_bda_cudagraphs=args.bda_graph),
                  patch.object(CUDAGraphTreeManager, "execute_node", replay)):
                for capture, model in ((False, reference), (True, candidate)):
                    stage = SimpleNamespace(language_model=torch.nn.Identity(), vision_model=model)
                    compile_model([stage], dynamic=False, vision=True, vision_units=True,
                                  vision_bda_cudagraphs=capture and args.bda_graph)
                generator = torch.Generator(device="cuda").manual_seed(args.seed)
                for step in range(args.updates):
                    for model in (reference, candidate):
                        model.zero_grad(set_to_none=True)
                    for slot in range(4):
                        layout = slot % 2
                        shape = (sum(sizes[layout]), 1, reference.config.hidden_size)
                        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
                        dy = torch.randn(shape, dtype=x.dtype, device=x.device, generator=generator) * 0.03125
                        dy[952:] = 0
                        phase = ("reference", step, slot)
                        expected = microbatch(forward_step, reference, x, dy, grids[layout], sizes[layout])
                        assert not counts[phase], "reference unexpectedly replayed a CUDA graph"
                        phase = ("candidate", step, slot)
                        actual = microbatch(candidate_forward, candidate, x, dy, grids[layout], sizes[layout])
                        errors = compare(actual, expected)
                        print(json.dumps({"update": step, "slot": slot, "layout": layout, "graphs_replayed": counts[phase],
                                          "output_dx_accumulated_dw_errors": errors}), flush=True)
                    expected_weights, expected_delta = update(reference)
                    actual_weights, actual_delta = update(candidate)
                    weight_errors = compare(actual_weights, expected_weights)
                    changed = [name for name, value in expected_delta.items() if torch.count_nonzero(value)]
                    assert set(changed) == {n for n, v in actual_delta.items() if torch.count_nonzero(v)}
                    assert {n.split(".")[0] for n in changed} == {"0", "1", "2"}
                    try:
                        delta_errors = compare({n: actual_delta[n] for n in changed}, {n: expected_delta[n] for n in changed})
                    except AssertionError as error:
                        name = str(error).split(" max_abs=", 1)[0]
                        if name in expected_delta and name in actual_delta:
                            print(json.dumps({"update": step, "delta_gate": "failed", "parameter": name,
                                              "absolute_weight_error": weight_errors.get(name),
                                              "delta_diagnostics": delta_diagnostics(actual_delta[name], expected_delta[name])}),
                                  flush=True)
                        raise
                    print(json.dumps({"update": step, "weight_errors": weight_errors, "update_delta_errors": delta_errors}), flush=True)
                if args.baseline_repeat:
                    assert not any(counts["candidate", step, slot] for step in range(args.updates) for slot in range(4)), \
                        "baseline unexpectedly replayed a CUDA graph"
                else:
                    assert all(counts["candidate", args.updates - 1, slot] for slot in range(4)), "missing final GA4 replay"
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=BASE / "init-recovered/iter_0000000")
    parser.add_argument("--config", type=Path, default=BASE / "work/configs/run" / CONFIG)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--no-mark", action="store_true")
    parser.add_argument("--bda-graph", action="store_true")
    parser.add_argument("--baseline-repeat", action="store_true")
    parser.add_argument("--seed", type=int, default=132)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.baseline_repeat == args.bda_graph:
        parser.error("select exactly one of --baseline-repeat or --bda-graph")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    from qwen_sft.megatron.compile import vision_cudagraph_microbatches
    fake = SimpleNamespace(pipeline_model_parallel_size=1, virtual_pipeline_model_parallel_size=None,
                           overlap_moe_expert_parallel_comm=False)
    sample = object()
    with patch.object(torch.compiler, "cudagraph_mark_step_begin") as mark:
        probe = vision_cudagraph_microbatches(lambda data, model: next(data), fake)
        assert probe(iter([sample]), None) is sample
        mark.assert_called_once()
    if args.updates < 2:
        parser.error("at least two GA4 updates are required to exercise post-update graph replay")
    weights = [load_layer_weights(args.checkpoint, i) for i in range(3)]
    assert all(len(w) == 12 and all(v.dtype == torch.bfloat16 and torch.isfinite(v).all() for v in w.values()) for w in weights)
    grids, sizes = frame_grids()
    print(json.dumps({"weights_per_layer": [len(w) for w in weights], "frame_lengths": sizes,
                      "ga": 4, "updates": args.updates, "seed": args.seed,
                      "mark_step_begin": not args.no_mark and not args.baseline_repeat,
                      "bda_graph": args.bda_graph, "baseline_repeat": args.baseline_repeat}), flush=True)
    if not args.preflight:
        run(args, weights, grids, sizes)
        print("PASS: native three-layer BF16 THD reentrant GA4 " +
              ("baseline-repeat numerical gate" if args.baseline_repeat else "numerical and CUDA graph replay gate"), flush=True)
