"""Three-lane, multi-rank native vision diagnostics with real FSDP2/TE Adam.

This script emits metrics only, never a numerical PASS. It runs three real
checkpoint vision blocks with real THD frame boundaries, but synthetic input
activations/upstream gradients; it is not an end-to-end VLM convergence test.
"""

import argparse
import json
import os
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from adam_state import read_adam_state
from gate import frame_grids
from gate_multi import forward_step, make_model
from metrics import compare_tensor, local_tensor
from weights import load_layer_weights


LANES = ("baseline_a", "baseline_b", "candidate")
PAIRS = (("baseline_b", "baseline_a"), ("candidate", "baseline_a"))


def read_fsdp_gradient(fsdp_param, *, final_microbatch):
    """Read native FSDP2's unreduced GA buffer or final reduced shard."""
    if final_microbatch:
        grad = fsdp_param.sharded_param.grad
        stage = "reduced_shard"
    else:
        accumulated = fsdp_param.unsharded_accumulated_grad
        unsharded = fsdp_param.unsharded_param.grad
        if accumulated is not None and unsharded is not None:
            raise RuntimeError("ambiguous FSDP accumulated gradient buffers")
        grad = accumulated if accumulated is not None else unsharded
        stage = "unreduced_resident"
    if grad is None:
        raise RuntimeError(f"missing {stage} FSDP gradient")
    return local_tensor(grad), stage


def weight_decay_groups(named_parameters):
    """Match Megatron's default BF16 AdamW: no decay for biases or 1-D tensors."""
    decay, no_decay = [], []
    for name, param in named_parameters:
        if not param.requires_grad:
            raise ValueError(f"vision parameter unexpectedly frozen: {name}")
        (no_decay if param.ndim == 1 or name.endswith(".bias") else decay).append(param)
    return [{"params": group, "weight_decay": value} for group, value in ((decay, 0.1), (no_decay, 0.0)) if group]


def _fsdp_entries(decoder):
    groups = decoder._get_fsdp_state()._fsdp_param_groups
    if len(groups) != 1:
        raise RuntimeError("expected one FSDP owner for the native vision decoder")
    group, = groups
    named = dict(decoder.named_parameters())
    name_by_id = {id(param): name for name, param in named.items()}
    entries = {}
    for fsdp_param in group.fsdp_params:
        name = name_by_id.get(id(fsdp_param.sharded_param))
        if name is None or name in entries:
            raise RuntimeError("vision FSDP parameter ownership does not match named parameters")
        entries[name] = fsdp_param
    if set(entries) != set(named):
        raise RuntimeError("vision FSDP parameter list is incomplete")
    return group, entries


def _optimizer(named_parameters):
    from megatron.core import optimizer
    from megatron.core.optimizer import OptimizerConfig
    from qwen_sft.megatron.fsdp import _torch_fsdp2_adam_storage

    cfg = OptimizerConfig(bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=False,
                          lr=1e-5, adam_beta1=0.9, adam_beta2=0.95, adam_eps=1e-8,
                          weight_decay=0.1, clip_grad=1.0)
    with _torch_fsdp2_adam_storage(bf16_moments=False, master_remainders=True):
        adam = optimizer.Adam(weight_decay_groups(named_parameters), lr=1e-5, betas=(0.9, 0.95),
                              eps=1e-8, weight_decay=0.1, adam_w_mode=True)
        return optimizer.Float16OptimizerWithFloat16Params(adam, cfg, None, None)


def _snapshot_gradients(entries, *, final_microbatch):
    gradients = {}
    stages = set()
    for name, fp in entries.items():
        grad, stage = read_fsdp_gradient(fp, final_microbatch=final_microbatch)
        if grad.device.type != "cuda":
            raise RuntimeError("vision gradients must stay on GPU")
        gradients[name] = grad.detach().clone()
        stages.add(stage)
    if len(stages) != 1:
        raise RuntimeError("inconsistent FSDP gradient stages")
    return gradients, stages.pop()


def _snapshot_adam(optimizer, entries):
    state = {}
    for name, fp in entries.items():
        parameter = fp.sharded_param
        values = read_adam_state(parameter, optimizer.optimizer.state[parameter])
        for kind, value in values.items():
            if value.device.type != "cuda":
                raise RuntimeError("vision optimizer state must stay on GPU")
            state[f"{kind}/{name}"] = value.detach().clone()
    return state


def _write_comparisons(stream, *, rank, step, slot, category, bundles, extra=None):
    names = set(bundles["baseline_a"])
    if any(set(bundle) != names for bundle in bundles.values()):
        raise RuntimeError(f"{category} tensor names differ across lanes")
    for trial, reference in PAIRS:
        for name in sorted(names):
            record = {"event": "tensor_metrics", "rank": rank, "step": step, "slot": slot,
                      "category": category, "name": name, "trial": trial, "reference": reference,
                      "metrics": compare_tensor(bundles[reference][name], bundles[trial][name])}
            if extra:
                record.update(extra)
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def run(args):
    from megatron.core import parallel_state, tensor_parallel
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.compile import compile_model, megatron_compiler_boundaries, vision_cudagraph_microbatches
    from qwen_sft.megatron.recipe import build_recipe
    from torch._inductor.cudagraph_trees import CUDAGraphTreeManager
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    if int(os.environ.get("WORLD_SIZE", "0")) != args.world_size or args.world_size not in (2, 8):
        raise ValueError("launch with torchrun and an explicitly matching world size of 2 or 8")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if torch.cuda.get_device_capability(local_rank) != (9, 0):
        raise RuntimeError("each rank requires an H100 CUDA device")
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(1234)
        mesh = init_device_mesh("cuda", (args.world_size,))
        settings = load_run_settings(args.config)
        if not settings.train.vision_bda_cudagraphs or not settings.train.torch_fsdp2_vision_stack:
            raise ValueError("the diagnostic requires the opt-in BDA + vision-stack configuration")
        weights = [load_layer_weights(args.checkpoint, i) for i in range(3)]
        if any(len(state) != 12 or any(value.dtype != torch.bfloat16 or not torch.isfinite(value).all()
                                        for value in state.values()) for state in weights):
            raise ValueError("three complete finite BF16 vision checkpoint layers are required")
        grids, sizes = frame_grids()
        with TemporaryDirectory() as tmp:
            provider = build_recipe(settings, Path(tmp)).model
            models = {}
            for lane in LANES:
                torch.manual_seed(617)
                torch.cuda.manual_seed(617)
                models[lane] = make_model(provider, weights)
            counts = Counter()
            phase = None
            native_execute = CUDAGraphTreeManager.execute_node

            def replay(manager, node, inputs):
                result = native_execute(manager, node, inputs)
                counts[phase] += 1
                return result

            with (megatron_compiler_boundaries(qwen4=False, torch_fsdp2=True, qwen35_bf16=True,
                                                vision_bda_cudagraphs=True),
                  patch.object(CUDAGraphTreeManager, "execute_node", replay)):
                for lane, model in models.items():
                    stage = SimpleNamespace(language_model=torch.nn.Identity(), vision_model=model)
                    compile_model([stage], dynamic=False, vision=True, vision_units=True,
                                  vision_bda_cudagraphs=(lane == "candidate"))
                    # Match Megatron's FSDP2 wrapper: optimizer gradient clipping
                    # needs this marker on the sharded Parameter/DTensor.
                    attributes = {name: {**vars(param), "is_torch_fsdp2_param": True}
                                  for name, param in model.decoder.named_parameters()}
                    fully_shard(model.decoder, mesh=mesh, reshard_after_forward=False)
                    for name, param in model.decoder.named_parameters():
                        vars(param).update(attributes[name])
                group_and_entries = {lane: _fsdp_entries(model.decoder) for lane, model in models.items()}
                optimizers = {lane: _optimizer(list(model.decoder.named_parameters())) for lane, model in models.items()}
                generator = torch.Generator(device="cuda").manual_seed(args.seed + rank * 1009)
                candidate_forward = vision_cudagraph_microbatches(forward_step, provider.transformer)
                args.output.mkdir(parents=True, exist_ok=True)
                with (args.output / f"rank_{rank:03d}.jsonl").open("x", buffering=1) as stream:
                    stream.write(json.dumps({"event": "configuration", "rank": rank, "world_size": args.world_size,
                                             "ga": 4, "updates": args.updates, "seed": args.seed,
                                             "mode": "three_vision_blocks_synthetic_activations",
                                             "optimizer": "TE_FusedAdam_FP32_master_remainders_FP32_moments",
                                             "lr": 1e-5, "betas": [0.9, 0.95], "eps": 1e-8,
                                             "weight_decay": 0.1, "clip_grad": 1.0,
                                             "timing": "instrumented_not_a_performance_benchmark",
                                             "frames": sizes, "numerical_pass": None}) + "\n")
                    initial = {lane: {name: local_tensor(fp.sharded_param).detach().clone()
                                      for name, fp in entries.items()}
                               for lane, (_, entries) in group_and_entries.items()}
                    _write_comparisons(stream, rank=rank, step=-1, slot=None, category="initial_bf16_weight",
                                       bundles=initial)
                    for name, reference in initial["baseline_a"].items():
                        if any(not torch.equal(reference, initial[lane][name]) for lane in LANES[1:]):
                            raise RuntimeError(f"unequal initial BF16 weights: {name}")
                    del initial
                    for step in range(args.updates):
                        for opt in optimizers.values():
                            opt.zero_grad()
                        for slot in range(4):
                            layout = slot % 2
                            shape = (sum(sizes[layout]), 1, models["baseline_a"].config.hidden_size)
                            data = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
                            dy = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator) * (0.03125 / 4)
                            dy[952:] = 0
                            activations, gradients = {}, {}
                            grad_stage = None
                            for lane in LANES:
                                model = models[lane]
                                final = slot == 3
                                model.decoder.set_requires_gradient_sync(final, recurse=False)
                                model.decoder.set_reshard_after_backward(final, recurse=False)
                                phase = (lane, step, slot)
                                function = candidate_forward if lane == "candidate" else forward_step
                                x, y = function(iter([(data, grids[layout], sizes[layout])]), model)
                                y.backward(dy)
                                torch.cuda.synchronize()
                                if x.grad is None or x.grad[sizes[layout][0]:].count_nonzero():
                                    raise RuntimeError(f"missing or cross-frame input gradient in {lane}")
                                if not x.grad[:sizes[layout][0]].count_nonzero():
                                    raise RuntimeError(f"empty first-frame input gradient in {lane}")
                                if sizes[layout][0] > 952 and not x.grad[952:sizes[layout][0]].count_nonzero():
                                    raise RuntimeError(f"stale frame boundary in {lane}")
                                group, entries = group_and_entries[lane]
                                if group.is_unsharded != (not final):
                                    raise RuntimeError(f"unexpected GA4 vision FSDP residency in {lane}")
                                grad, stage = _snapshot_gradients(entries, final_microbatch=final)
                                if grad_stage is not None and grad_stage != stage:
                                    raise RuntimeError("FSDP gradient stages differ across lanes")
                                grad_stage = stage
                                activations[lane] = {"input": x.detach().clone(), "output": y.detach().clone(),
                                                     "input_grad": x.grad.detach().clone(),
                                                     "upstream_gradient": dy.detach().clone()}
                                gradients[lane] = grad
                                stream.write(json.dumps({"event": "microbatch", "rank": rank, "step": step,
                                                         "slot": slot, "lane": lane, "frame_sizes": sizes[layout],
                                                         "gradient_stage": stage, "graph_replays": counts[phase]}) + "\n")
                            _write_comparisons(stream, rank=rank, step=step, slot=slot, category="activations",
                                               bundles=activations)
                            _write_comparisons(stream, rank=rank, step=step, slot=slot, category="parameter_gradient",
                                               bundles=gradients, extra={"gradient_stage": grad_stage})
                            del activations, gradients
                        prepared = {}
                        norms = {}
                        for lane, opt in optimizers.items():
                            if opt.prepare_grads():
                                raise RuntimeError(f"nonfinite optimizer gradients in {lane}")
                            norms[lane] = float(opt.clip_grad_norm(1.0))
                            if not torch.isfinite(torch.tensor(norms[lane])):
                                raise RuntimeError(f"nonfinite gradient norm in {lane}")
                            entries = group_and_entries[lane][1]
                            prepared[lane] = {}
                            for name, fp in entries.items():
                                grad = fp.sharded_param.decoupled_grad
                                if grad is None or local_tensor(grad).dtype != torch.float32:
                                    raise RuntimeError(f"missing FP32 clipped gradient in {lane}/{name}")
                                prepared[lane][name] = local_tensor(grad).detach().clone()
                        stream.write(json.dumps({"event": "grad_norm", "rank": rank, "step": step,
                                                 "values": norms}, allow_nan=False) + "\n")
                        _write_comparisons(stream, rank=rank, step=step, slot=None, category="clipped_fp32_gradient",
                                           bundles=prepared)
                        del prepared
                        for lane, opt in optimizers.items():
                            if not opt.step_with_ready_grads():
                                raise RuntimeError(f"optimizer update was skipped in {lane}")
                        torch.cuda.synchronize()
                        states = {lane: _snapshot_adam(opt, group_and_entries[lane][1])
                                  for lane, opt in optimizers.items()}
                        _write_comparisons(stream, rank=rank, step=step, slot=None, category="adam_state",
                                           bundles=states)
                        del states
                    stream.write(json.dumps({"event": "complete_metrics_only", "rank": rank,
                                             "updates_completed": args.updates, "numerical_pass": None,
                                             "candidate_last_update_replays": [counts["candidate", args.updates - 1, slot]
                                                                                 for slot in range(4)],
                                             "baseline_graph_replays": sum(counts[lane, step, slot]
                                                                             for lane in LANES[:2]
                                                                             for step in range(args.updates)
                                                                             for slot in range(4))}) + "\n")
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True, choices=(2, 8))
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=132)
    args = parser.parse_args()
    if args.updates < 3 or args.seed < 0:
        parser.error("at least three updates and a nonnegative seed are required")
    run(args)
