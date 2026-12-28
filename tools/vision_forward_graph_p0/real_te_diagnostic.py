"""Metrics-only disposable TE/FSDP2 probe, no-grad layer graphs and native backward.

Uses 1 or 3 independently captured native checkpoint layers, not a grouped
graph or an end-to-end VLM. No automatic PASS and no production integration.
"""

import argparse
import json
import os
import sys
from datetime import timedelta
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vision_bda_graph_gate"))
from capture import CapturedLayer
from fsdp_adam_metrics import (LANES, _fsdp_entries, _optimizer, _snapshot_adam,
                               _snapshot_gradients, _write_comparisons)
from gate import frame_grids
from gate_multi import forward_step, make_model
from metrics import local_tensor
from weights import load_layer_weights


def run(args):
    from megatron.core import parallel_state, tensor_parallel
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise ValueError("the exploratory probe requires exactly two ranks")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("the probe requires H100")
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(1234)
        mesh = init_device_mesh("cuda", (2,))
        weights = [load_layer_weights(args.checkpoint, i) for i in range(args.layers)]
        grids, sizes = frame_grids()
        settings = load_run_settings(args.config)
        with TemporaryDirectory() as tmp:
            provider = build_recipe(settings, Path(tmp)).model
            models = {}
            for lane in LANES:
                torch.manual_seed(617)
                torch.cuda.manual_seed(617)
                models[lane] = make_model(provider, weights)
                decoder = models[lane].decoder
                attrs = {name: {**vars(p), "is_torch_fsdp2_param": True}
                         for name, p in decoder.named_parameters()}
                fully_shard(decoder, mesh=mesh, reshard_after_forward=False)
                for name, param in decoder.named_parameters():
                    vars(param).update(attrs[name])
            owners = {lane: _fsdp_entries(model.decoder) for lane, model in models.items()}
            optimizers = {lane: _optimizer(list(model.decoder.named_parameters())) for lane, model in models.items()}
            candidate = models["candidate"]
            active = {"captures": None, "offsets": None, "slot": None}
            for index, layer in enumerate(candidate.decoder.layers):
                if layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks:
                    raise RuntimeError("unexpected visual layer hooks")
                native = layer.forward

                def wrapped(hidden, *positional, _layer=layer, _native=native, _index=index, **kwargs):
                    if positional:
                        raise RuntimeError("unexpected positional vision layer inputs")
                    if torch.is_grad_enabled():
                        if active["captures"] is None or _index not in active["captures"]:
                            raise RuntimeError("checkpoint recompute lacks its forward lease")
                        active["captures"][_index].parameters.verify(_layer.named_parameters())
                        return _native(hidden, **kwargs)
                    if active["captures"] is None or _index in active["captures"]:
                        raise RuntimeError("invalid or duplicate microbatch capture")
                    if not owners["candidate"][0].is_unsharded:
                        raise RuntimeError("FSDP vision parameters are not resident")
                    owned = {id(fp.unsharded_param) for fp in owners["candidate"][1].values()}
                    if any(id(param) not in owned for param in _layer.parameters()):
                        raise RuntimeError("a captured layer parameter is not owned by the unsharded FSDP group")
                    captured = CapturedLayer(_layer, _native, hidden, kwargs,
                                             offsets=active["offsets"], layer_index=_index)
                    active["captures"][_index] = captured
                    initial, _ = captured.replay(hidden, kwargs, active["offsets"])
                    split = active["offsets"][1]
                    if split >= hidden.shape[0]:
                        raise RuntimeError("the cross-frame perturbation needs at least two frames")
                    first, other = initial[:split].clone(), initial[split:].clone()
                    altered = hidden.clone()
                    altered[split:].add_(1)
                    changed, _ = captured.replay(altered, kwargs, active["offsets"])
                    if not torch.equal(first, changed[:split]):
                        raise RuntimeError("perturbing other frames changed the first frame")
                    if torch.equal(other, changed[split:]):
                        raise RuntimeError("frame perturbation did not exercise the changed frames")
                    return captured.replay(hidden, kwargs, active["offsets"])

                layer.forward = wrapped
            generator = torch.Generator(device="cuda").manual_seed(args.seed + rank * 1009)
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / f"rank_{rank:03d}.jsonl").open("x", buffering=1) as stream:
                stream.write(json.dumps({"event": "configuration", "rank": rank, "world_size": 2,
                                         "layers": args.layers, "ga": 4, "updates": args.updates,
                                         "mode": "synthetic_activations_real_TE_FSDP_TH",
                                         "graph_scope": "independent_single_layer_no_grad_forward",
                                         "backward": "native_checkpoint_recompute",
                                         "known_limitation": "opaque_TE_state_not_proven",
                                         "numerical_pass": None}) + "\n")
                initial = {lane: {name: local_tensor(fp.sharded_param).detach().clone()
                                  for name, fp in entries.items()} for lane, (_, entries) in owners.items()}
                _write_comparisons(stream, rank=rank, step=-1, slot=None, category="initial_weight", bundles=initial)
                if any(not torch.equal(initial["baseline_a"][name], initial[lane][name])
                       for name in initial["baseline_a"] for lane in LANES[1:]):
                    raise RuntimeError("initial model weights differ")
                del initial
                for step in range(args.updates):
                    for opt in optimizers.values():
                        opt.zero_grad()
                    live_graphs = []
                    for slot in range(4):
                        layout = slot % 2
                        shape = (sum(sizes[layout]), 1, candidate.config.hidden_size)
                        data = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
                        dy = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator) * (0.03125 / 4)
                        dy[sizes[layout][0]:] = 0
                        activations, gradients = {}, {}
                        for lane in LANES:
                            model = models[lane]
                            model.decoder.set_requires_gradient_sync(slot == 3, recurse=False)
                            model.decoder.set_reshard_after_backward(slot == 3, recurse=False)
                            if lane == "candidate":
                                active.update(captures={}, offsets=tuple([0, *accumulate(sizes[layout])]), slot=slot)
                            x, y = forward_step(iter([(data, grids[layout], sizes[layout])]), model)
                            y.backward(dy)
                            torch.cuda.synchronize()
                            if x.grad is None or x.grad[sizes[layout][0]:].count_nonzero():
                                raise RuntimeError("cross-frame or missing input gradient")
                            if not x.grad[:sizes[layout][0]].count_nonzero():
                                raise RuntimeError("empty first-frame gradient")
                            group, entries = owners[lane]
                            if group.is_unsharded != (slot != 3):
                                raise RuntimeError("unexpected FSDP microbatch residency")
                            grads, stage = _snapshot_gradients(entries, final_microbatch=(slot == 3))
                            gradients[lane] = grads
                            activations[lane] = {"input": x.detach().clone(), "output": y.detach().clone(),
                                                 "input_grad": x.grad.detach().clone(), "upstream": dy.detach().clone()}
                            if lane == "candidate":
                                if len(active["captures"]) != args.layers:
                                    raise RuntimeError("not every candidate layer captured")
                                live_graphs.append(active["captures"])
                                active.update(captures=None, offsets=None, slot=None)
                            stream.write(json.dumps({"event": "microbatch", "rank": rank, "step": step,
                                                     "slot": slot, "lane": lane, "gradient_stage": stage,
                                                     "frame_sizes": sizes[layout],
                                                     "graph_replays": 3 * args.layers if lane == "candidate" else 0,
                                                     "cross_frame_perturbation": "checked" if lane == "candidate" else None}) + "\n")
                        _write_comparisons(stream, rank=rank, step=step, slot=slot,
                                           category="activations", bundles=activations)
                        _write_comparisons(stream, rank=rank, step=step, slot=slot,
                                           category="parameter_gradient", bundles=gradients)
                    # Retain all four independent slots through their completed backwards.
                    if len(live_graphs) != 4:
                        raise RuntimeError("incomplete independent GA slot set")
                    for lane, opt in optimizers.items():
                        if opt.prepare_grads():
                            raise RuntimeError("optimizer gradient overflow")
                        norm = float(opt.clip_grad_norm(1.0))
                        if not torch.isfinite(torch.tensor(norm)):
                            raise RuntimeError("nonfinite optimizer gradient norm")
                        stream.write(json.dumps({"event": "grad_norm", "rank": rank, "step": step,
                                                 "lane": lane, "value": norm}, allow_nan=False) + "\n")
                    # No graph may borrow FSDP all-gather storage across optimizer update.
                    active.update(captures=None, offsets=None, slot=None)
                    del live_graphs
                    for opt in optimizers.values():
                        if not opt.step_with_ready_grads():
                            raise RuntimeError("optimizer update skipped")
                    torch.cuda.synchronize()
                    states = {lane: _snapshot_adam(opt, owners[lane][1]) for lane, opt in optimizers.items()}
                    _write_comparisons(stream, rank=rank, step=step, slot=None, category="adam_state", bundles=states)
                stream.write(json.dumps({"event": "complete_metrics_only", "rank": rank,
                                         "updates_completed": args.updates, "numerical_pass": None}) + "\n")
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=(1, 3), required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=132)
    args = parser.parse_args()
    if args.updates < 3 or args.seed < 0:
        parser.error("at least three updates and a nonnegative seed are required")
    run(args)
