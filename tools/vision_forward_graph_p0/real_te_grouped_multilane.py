"""Disposable four-lane 3-layer single-graph THD/checkpoint diagnostic.

One graph spans three native no-grad forwards; backward uses three native
reentrant checkpoints. No automatic PASS or production integration.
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
from capture import _observe, _observed_diff
from grouped_capture import GroupedCapture
from lifecycle import GenerationClock
from multilane import CANDIDATES, LANES, PAIRS, rotating_lanes, write_comparisons
from perturb import frame_isolation
from rng_trace import CUDAState, transition
from fsdp_adam_metrics import _fsdp_entries, _optimizer, _snapshot_adam, _snapshot_gradients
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
    torch.cuda.reset_peak_memory_stats()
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
            rng = CUDAState(torch.device("cuda", torch.cuda.current_device()))
            torch.manual_seed(args.seed + rank * 1009)
            initial_rng = rng.take()
            lane_rng = {lane: initial_rng for lane in LANES}
            clock = GenerationClock()
            active = {"captures": None, "offsets": None, "slot": None, "step": None,
                      "lane": None, "records": None, "probing": False}
            native_for = {lane: tuple(layer.forward for layer in model.decoder.layers)
                          for lane, model in models.items()}
            for lane, model in models.items():
                for index, layer in enumerate(model.decoder.layers):
                    if layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks:
                        raise RuntimeError("unexpected visual layer hooks")
                    native = layer.forward

                    def wrapped(hidden, *positional, _layer=layer, _native=native, _index=index,
                                _lane=lane, _model=model, **kwargs):
                        if positional or active["lane"] != _lane:
                            raise RuntimeError("unexpected vision layer execution context")
                        recompute = torch.is_grad_enabled()
                        phase = "checkpoint_recompute" if recompute else "logical_forward"

                        def record(stage, iteration, detail):
                            if active["probing"] and stage == "group_replay":
                                stage = "frame_perturbation_group_replay"
                            row = {"event": "rng_transition", "rank": rank, "step": active["step"],
                                   "slot": active["slot"], "lane": _lane, "layer": _index,
                                   "stage": stage, "iteration": iteration, "transition": detail}
                            stream.write(json.dumps(row, allow_nan=False) + "\n")

                        def perturb_each_frame(original, before_rng, after_rng, invoke):
                            if len(active["offsets"]) < 3:
                                raise RuntimeError("frame isolation needs at least two frames")
                            original_value = original[0].detach().clone()
                            original_transition = transition(rng.describe(before_rng), rng.describe(after_rng))
                            for frame, (start, end) in enumerate(zip(active["offsets"], active["offsets"][1:])):
                                altered = hidden.clone()
                                altered[start:end].add_(1)
                                rng.restore(before_rng)
                                observed = _observe(_layer, hidden.device)
                                active["probing"] = True
                                try:
                                    changed = invoke(altered)
                                finally:
                                    active["probing"] = False
                                torch.cuda.synchronize(hidden.device)
                                perturb_after_rng = rng.take()
                                diff = _observed_diff(observed, _observe(_layer, hidden.device))
                                if diff["named_buffers_changed"] or diff["named_buffers_nonfinite"]:
                                    raise RuntimeError(f"named buffers changed during frame probe: {diff}")
                                stats = frame_isolation(original_value, changed[0], active["offsets"], frame)
                                same_rng = (transition(rng.describe(before_rng), rng.describe(perturb_after_rng))
                                            == original_transition)
                                stream.write(json.dumps({"event": "frame_perturbation", "rank": rank,
                                                         "step": active["step"], "slot": active["slot"],
                                                         "lane": _lane, "layer": _index, "frame": frame,
                                                         "same_rng_transition": same_rng, **stats}) + "\n")
                                if not (same_rng and stats["other_frames_bitwise_equal"]
                                        and stats["perturbed_frame_changed"]):
                                    raise RuntimeError("frame isolation or RNG transition failed")
                            rng.restore(after_rng)
                            return original_value, original[1]

                        if _lane in CANDIDATES and not recompute:
                            if active["captures"] is None:
                                raise RuntimeError("missing microbatch capture context")
                            if not owners[_lane][0].is_unsharded:
                                raise RuntimeError("FSDP vision parameters are not resident")
                            owned = {id(fp.unsharded_param) for fp in owners[_lane][1].values()}
                            if any(id(param) not in owned for layer in _model.decoder.layers for param in layer.parameters()):
                                raise RuntimeError("captured parameter is not owned by the FSDP group")
                            if _index == 0:
                                if active["captures"]:
                                    raise RuntimeError("duplicate grouped forward")
                                graph = GroupedCapture(tuple(_model.decoder.layers), native_for[_lane], hidden, kwargs,
                                                       offsets=active["offsets"], record=record, clock=clock)
                                active["captures"][0] = graph
                                original = tuple(value.detach().clone() for value in
                                                 graph.replay(hidden, kwargs, active["offsets"]))
                                for frame, (start, end) in enumerate(zip(active["offsets"], active["offsets"][1:])):
                                    altered = hidden.clone()
                                    altered[start:end].add_(1)
                                    rng.restore(graph.before[0])
                                    active["probing"] = True
                                    try:
                                        changed = graph.replay(altered, kwargs, active["offsets"], check_reference=False)
                                    finally:
                                        active["probing"] = False
                                    for boundary, (reference, value) in enumerate(zip(original, changed, strict=True)):
                                        stats = frame_isolation(reference, value, active["offsets"], frame)
                                        stream.write(json.dumps({"event": "frame_perturbation", "rank": rank,
                                                                 "step": active["step"], "slot": active["slot"],
                                                                 "lane": _lane, "layer": boundary, "frame": frame,
                                                                 "same_rng_transition": True, **stats}) + "\n")
                                        if not (stats["other_frames_bitwise_equal"] and stats["perturbed_frame_changed"]):
                                            raise RuntimeError("grouped frame isolation failed")
                                rng.restore(graph.before[0])
                                graph.replay(hidden, kwargs, active["offsets"])
                            else:
                                if set(active["captures"]) != {0}:
                                    raise RuntimeError("missing grouped checkpoint boundaries")
                                graph = active["captures"][0]
                                graph.validate_context(hidden, kwargs, active["offsets"])
                                if not torch._C._is_alias_of(hidden, graph.outputs[_index - 1]):
                                    raise RuntimeError("checkpoint boundary did not retain the declared group output")
                            if rng.describe(rng.take()) != rng.describe(graph.before[_index]):
                                if _index != 0:
                                    raise RuntimeError("unexpected checkpoint-entry RNG state")
                            detail = transition(rng.describe(graph.before[_index]), rng.describe(graph.after[_index]))
                            active["records"][_lane][("logical_forward", _index)] = detail
                            record("logical_forward_native_dryrun_and_restore", None, detail)
                            rng.restore(graph.after[_index])
                            return graph.outputs[_index], None
                        if _lane in CANDIDATES:
                            if active["captures"] is None or set(active["captures"]) != {0}:
                                raise RuntimeError("checkpoint recompute lacks its forward lease")
                            active["captures"][0]._verify_leases()
                        before = rng.take()
                        result = _native(hidden, **kwargs)
                        torch.cuda.synchronize(hidden.device)
                        after = rng.take()
                        detail = transition(rng.describe(before), rng.describe(after))
                        active["records"][_lane][(phase, _index)] = detail
                        record(phase, None, detail)
                        if not recompute:
                            return perturb_each_frame(result, before, after, lambda changed: _native(changed, **kwargs))
                        return result

                    layer.forward = wrapped
            generator = torch.Generator(device="cuda").manual_seed(args.seed + rank * 1009)
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / f"rank_{rank:03d}.jsonl").open("x", buffering=1) as stream:
                stream.write(json.dumps({"event": "configuration", "rank": rank, "world_size": 2,
                                         "layers": args.layers, "ga": 4, "updates": args.updates,
                                         "lanes": LANES, "pairs": PAIRS, "seed": args.seed,
                                         "lane_order": "balanced 4-permutation schedule indexed by (update + microbatch) mod 4",
                                         "mode": "synthetic_activations_real_TE_FSDP_TH",
                                         "graph_scope": "one_three_layer_no_grad_forward",
                                         "backward": "native_checkpoint_recompute",
                                         "candidate_boundary_rng": "native_dryrun_then_explicit_per_checkpoint_restore",
                                         "internal_graph_rng_limit": "intermediate_graph_rng_states_not_observed",
                                         "rng_scope": "CPU, default CUDA generator and Megatron tracker",
                                         "warmup_capture_rng": "snapshot then restore before logical replay",
                                         "known_limitation": "opaque_TE_state_not_proven",
                                         "numerical_pass": None}) + "\n")
                initial = {lane: {name: local_tensor(fp.sharded_param).detach().clone()
                                  for name, fp in entries.items()} for lane, (_, entries) in owners.items()}
                write_comparisons(stream, rank=rank, step=-1, slot=None, category="initial_weight", bundles=initial)
                if any(not torch.equal(initial["baseline_a"][name], initial[lane][name])
                       for name in initial["baseline_a"] for lane in LANES[1:]):
                    raise RuntimeError("initial model weights differ")
                del initial
                for step in range(args.updates):
                    for opt in optimizers.values():
                        opt.zero_grad()
                    live_graphs = {lane: [] for lane in CANDIDATES}
                    for slot in range(4):
                        layout = slot % 2
                        shape = (sum(sizes[layout]), 1, models["baseline_a"].config.hidden_size)
                        data = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
                        dy = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator) * (0.03125 / 4)
                        dy[sizes[layout][0]:] = 0
                        activations, gradients = {}, {}
                        records = {lane: {} for lane in LANES}
                        lane_order = rotating_lanes(step, slot)
                        stream.write(json.dumps({"event": "lane_order", "rank": rank, "step": step,
                                                 "slot": slot, "lanes": lane_order}) + "\n")
                        for lane in lane_order:
                            model = models[lane]
                            rng.restore(lane_rng[lane])
                            active.update(lane=lane, step=step, slot=slot, records=records,
                                          offsets=tuple([0, *accumulate(sizes[layout])]))
                            model.decoder.set_requires_gradient_sync(slot == 3, recurse=False)
                            model.decoder.set_reshard_after_backward(slot == 3, recurse=False)
                            if lane in CANDIDATES:
                                active["captures"] = {}
                            x, y = forward_step(iter([(data, grids[layout], sizes[layout])]), model)
                            forward_after = rng.take()
                            y.backward(dy)
                            torch.cuda.synchronize()
                            backward_after = rng.take()
                            stream.write(json.dumps({"event": "checkpoint_outer_rng", "rank": rank, "step": step,
                                                     "slot": slot, "lane": lane,
                                                     "state_after_forward": rng.describe(forward_after),
                                                     "state_after_backward": rng.describe(backward_after),
                                                     "restored": rng.describe(forward_after) == rng.describe(backward_after)}) + "\n")
                            lane_rng[lane] = backward_after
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
                            if lane in CANDIDATES:
                                if set(active["captures"]) != {0}:
                                    raise RuntimeError("missing single grouped candidate graph")
                                live_graphs[lane].append(active["captures"])
                                active["captures"] = None
                            stream.write(json.dumps({"event": "microbatch", "rank": rank, "step": step,
                                                     "slot": slot, "lane": lane, "gradient_stage": stage,
                                                     "frame_sizes": sizes[layout],
                                                     "intended_logical_group_replays": 1 if lane in CANDIDATES else 0,
                                                     "actual_group_replays": len(sizes[layout]) + 2 if lane in CANDIDATES else 0}) + "\n")
                        for lane in LANES:
                            for index in range(args.layers):
                                forward = records[lane].get(("logical_forward", index))
                                recompute = records[lane].get(("checkpoint_recompute", index))
                                if forward is None or recompute is None:
                                    raise RuntimeError("missing per-layer logical forward or checkpoint RNG trace")
                                stream.write(json.dumps({"event": "checkpoint_layer_rng", "rank": rank, "step": step,
                                                         "slot": slot, "lane": lane, "layer": index,
                                                         "matches_forward": forward == recompute,
                                                         "candidate_forward_source": "native_dryrun_restore" if lane in CANDIDATES else None}) + "\n")
                        for lane, reference in PAIRS:
                            for index in range(args.layers):
                                for phase in ("logical_forward", "checkpoint_recompute"):
                                    stream.write(json.dumps({"event": "rng_comparison", "rank": rank, "step": step,
                                                             "slot": slot, "lane": lane, "reference": reference,
                                                             "layer": index, "phase": phase,
                                                             "matches_baseline": records[lane][phase, index] ==
                                                                                 records[reference][phase, index]}) + "\n")
                        write_comparisons(stream, rank=rank, step=step, slot=slot,
                                          category="activations", bundles=activations)
                        write_comparisons(stream, rank=rank, step=step, slot=slot,
                                          category="parameter_gradient", bundles=gradients)
                    # Retain all four independent slots through their completed backwards.
                    if any(len(live_graphs[lane]) != 4 for lane in CANDIDATES):
                        raise RuntimeError("incomplete independent GA slot set")
                    for lane in rotating_lanes(step, 0):
                        opt = optimizers[lane]
                        rng.restore(lane_rng[lane])
                        before_prepare = rng.take()
                        if opt.prepare_grads():
                            raise RuntimeError("optimizer gradient overflow")
                        norm = float(opt.clip_grad_norm(1.0))
                        if not torch.isfinite(torch.tensor(norm)):
                            raise RuntimeError("nonfinite optimizer gradient norm")
                        stream.write(json.dumps({"event": "grad_norm", "rank": rank, "step": step,
                                                 "lane": lane, "value": norm}, allow_nan=False) + "\n")
                        lane_rng[lane] = rng.take()
                        stream.write(json.dumps({"event": "rng_optimizer_prepare", "rank": rank, "step": step,
                                                 "lane": lane, "transition": transition(rng.describe(before_prepare),
                                                                                          rng.describe(lane_rng[lane]))}) + "\n")
                    # Keep graph handles only for a negative invalidation check.
                    # They must never launch after this explicit epoch change.
                    active.update(captures=None, offsets=None, slot=None)
                    stale = [graph for lane in CANDIDATES for slot_graphs in live_graphs[lane]
                             for graph in slot_graphs.values()]
                    clock.before_optimizer_step()
                    for graph in stale:
                        try:
                            graph.replay(None, None, None)
                        except RuntimeError as error:
                            if "invalidated before optimizer update" not in str(error):
                                raise
                        else:
                            raise RuntimeError("stale graph replay was not rejected before update")
                    for lane in rotating_lanes(step, 0):
                        opt = optimizers[lane]
                        rng.restore(lane_rng[lane])
                        before_step = rng.take()
                        if not opt.step_with_ready_grads():
                            raise RuntimeError("optimizer update skipped")
                        lane_rng[lane] = rng.take()
                        stream.write(json.dumps({"event": "rng_optimizer_step", "rank": rank, "step": step,
                                                 "lane": lane, "transition": transition(rng.describe(before_step),
                                                                                          rng.describe(lane_rng[lane]))}) + "\n")
                    torch.cuda.synchronize()
                    for graph in stale:
                        try:
                            graph.replay(None, None, None)
                        except RuntimeError as error:
                            if "invalidated before optimizer update" not in str(error):
                                raise
                        else:
                            raise RuntimeError("stale graph replay was not rejected after update")
                    stream.write(json.dumps({"event": "stale_graph_rejected", "rank": rank, "step": step,
                                             "graph_handles": len(stale), "before_and_after_update": True,
                                             "cuda_replay_launched": False}) + "\n")
                    del stale, live_graphs
                    states = {lane: _snapshot_adam(opt, owners[lane][1]) for lane, opt in optimizers.items()}
                    write_comparisons(stream, rank=rank, step=step, slot=None, category="adam_state", bundles=states)
                memory = torch.cuda.memory_stats()
                stream.write(json.dumps({"event": "memory", "rank": rank,
                                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                         "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                                         "num_alloc_retries": memory.get("num_alloc_retries", 0),
                                         "num_ooms": memory.get("num_ooms", 0)}, allow_nan=False) + "\n")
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
    parser.add_argument("--layers", type=int, choices=(3,), required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=132)
    args = parser.parse_args()
    if args.updates < 3 or args.seed < 0:
        parser.error("at least three updates and a nonnegative seed are required")
    run(args)
