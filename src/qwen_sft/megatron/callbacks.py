"""Tie native optimizer and durability events to the external loader."""

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallelV1
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback

from qwen_sft.checkpoint import publish_completion, truncate_trace


def _sample_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    flat = tensor.detach().reshape(-1)
    return flat[::max(1, flat.numel() // 256)][:256].to(device="cpu", dtype=torch.float32, copy=True)


class _EngramRowsProbe:
    """Compare requested owner rows in the optimizer's authoritative weight."""

    def __init__(self, name, parameter, optimizer):
        self.name = name
        self.parameter = parameter
        self.weight = parameter.detach().to_local() if isinstance(parameter, DTensor) else parameter
        self.weight_source = "model"
        self.start = 0
        for opt in getattr(optimizer, "chained_optimizers", (optimizer,)):
            local_master = getattr(opt, "local_master_weight", None)
            if local_master is not None and (master := local_master(parameter)) is not None:
                if master.dtype != torch.float32 or master.shape != self.weight.shape:
                    raise RuntimeError("Engram CPU master does not match its native FSDP row shard")
                self.weight = master
                self.weight_source = "fp32_master"
                break
            owner = getattr(opt, "model_param_group_index_map", {}).get(parameter)
            if owner is None:
                continue
            group, index = owner
            shard = opt.optimizer.param_groups[group]["params"][index]
            master = getattr(opt.optimizer, "param_to_inner_param", {}).get(shard)
            if master is not None and master.dtype == torch.float32:
                self.weight = master
                self.weight_source = "fp32_master"
                self.start, end = opt._local_param_range(parameter)
                if self.weight.numel() != end - self.start:
                    raise RuntimeError("Engram master weight does not match its local optimizer range")
            break
        self.reset()

    def reset(self):
        self.indices = self.before = None
        self.sampled_rows = 0

    @torch.no_grad()
    def observe_rows(self, rows):
        if self.indices is not None or not rows.numel() or is_activation_recomputing():
            return
        width = self.parameter.shape[1]
        samples = rows[::max(1, rows.numel() // 64)][:64].to(self.weight.device).unique()
        indices = (samples[:, None] * width + torch.arange(width, device=samples.device)).flatten()
        in_shard = (indices >= self.start) & (indices < self.start + self.weight.numel())
        indices = indices[in_shard]
        if indices.numel():
            self.indices = indices
            self.sampled_rows = int((indices // width).unique().numel())
            self.before = self.weight.flatten()[indices - self.start].to(device="cpu", dtype=torch.float32)

    @torch.no_grad()
    def result(self):
        current = torch.empty(0, device="cpu", dtype=torch.float32)
        changed = 0
        changed_with_grad = None
        grad_max = None
        digest = hashlib.sha256()
        if self.indices is not None:
            current = self.weight.flatten()[self.indices - self.start].to(device="cpu", dtype=torch.float32)
            updated = current != self.before
            changed = int(torch.count_nonzero(updated))
            digest.update(self.indices.cpu().numpy().tobytes())
            grad = getattr(self.parameter, "main_grad", self.parameter.grad)
            if grad is not None:
                if isinstance(grad, DTensor):
                    grad = grad.to_local()
                sampled_grad = grad.flatten()[self.indices.to(grad.device)].to(device="cpu", dtype=torch.float32)
                grad_max = float(sampled_grad.abs().max())
                changed_with_grad = int(torch.count_nonzero(updated & sampled_grad.ne(0)))
        digest.update(current.numpy().tobytes())
        return {
            "name": self.name,
            "changed_values": changed,
            "sampled_values": current.numel(),
            "sampled_rows": self.sampled_rows,
            "sample_sha256": digest.hexdigest(),
            "grad_max_abs": grad_max,
            "changed_values_with_grad": changed_with_grad,
            "weight_source": self.weight_source,
        }


@torch.no_grad()
def _prewarm_fsdp2_scalar_collectives(model, optimizer, mesh):
    """Initialize the NCCL communicators used by native token normalization and clipping."""
    from megatron.core.pipeline_parallel.utils import get_pp_last_rank

    groups = model.pg_collection
    dp_tokens = getattr(groups, "dp_cp_gtp_remat", None) or groups.dp_cp
    device = next(model.parameters()).device
    tokens = torch.zeros((), dtype=torch.int32, device=device)
    dist.broadcast(tokens, src=get_pp_last_rank(groups.pp), group=groups.pp)
    dist.all_reduce(tokens, group=dp_tokens)

    # get_grad_norm_fp32 first reduces the FP32 scalar over its DTensor's
    # shard group, then over the optimizer's grad-stats group (including PP/TP=1).
    norm = torch.zeros(1, dtype=torch.float32, device=device)
    dist.all_reduce(norm, group=mesh.get_group())
    optimizers = getattr(optimizer, "chained_optimizers", (optimizer,))
    for group in dict.fromkeys(opt.get_grad_stats_parallel_group() for opt in optimizers):
        dist.all_reduce(norm, group=group)
        # Megatron also checks registered gradient norm groups using an int32 flag.
        dist.all_reduce(tokens.view(1), op=dist.ReduceOp.MAX, group=group)
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


class ActionTrainCallback(Callback):
    def __init__(self, runtime, out: Path, resume_iteration: int | None, *, loss_reports=None,
                 auxiliary_reports=None, router_metrics_interval: int = 0, text_only: bool = False, telemetry=None,
                 prewarm_fsdp2_scalar_collectives: bool = False, context_parallel_size: int = 1):
        self.prewarm_fsdp2_scalar_collectives = prewarm_fsdp2_scalar_collectives
        self.telemetry = telemetry
        self._telemetry_step_started = None
        self.text_only = text_only
        self.runtime = runtime
        self.out = out
        self.resume_iteration = resume_iteration
        self.learning_rate = None
        self.trace = None
        self.loss_reports = loss_reports
        self.auxiliary_reports = auxiliary_reports
        self.vision_forwards = 0
        self.param_probes = {}
        self.router_metrics_interval = router_metrics_interval
        self.router_trace = None
        self._router_hooks = []
        self._router_topk = {}
        self._router_keys = {}
        self._router_counts = {}
        self._observe_routers = False
        self._engram = None
        self._tp_rank = 0
        self._tp_size = 1
        self._cp_size = context_parallel_size
        self._cp_group = None
        self._cp_rank = 0

    def _trace_directory(self, name: str) -> Path:
        directory = self.out / name
        if self._cp_rank:
            directory /= f"cp_rank_{self._cp_rank:05d}"
        if self._tp_rank:
            # TP0 owns the DP-level record. Other lanes still cover distinct EP owners.
            directory /= f"tp_rank_{self._tp_rank:05d}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def on_train_start(self, context):
        loader = self.runtime.loader
        buffer = getattr(self.runtime, "update_buffer", None)
        if buffer is not None and buffer.loader is not loader:
            raise RuntimeError("Update buffer and runtime refer to different loaders")
        expected = self.resume_iteration or 0
        state = buffer.save_state() if buffer is not None else loader.save_state()
        if context.train_state.iteration != expected or state["iteration"] != expected:
            raise RuntimeError("Model and loader disagree on the starting iteration")
        wrapped_model = context.model[0]
        model = unwrap_model(wrapped_model)
        if self.prewarm_fsdp2_scalar_collectives:
            _prewarm_fsdp2_scalar_collectives(model, context.optimizer, wrapped_model.device_mesh)
            if dist.get_rank() == 0:
                print("Completed FSDP2 token-count and gradient-norm collective prewarm", flush=True)
        if isinstance(wrapped_model, FullyShardedDataParallelV1):
            # V1's adapter wraps the inner MegatronFSDP engine, whose .module
            # can still be a Float16Module. Observe the actual VL stage.
            model = unwrap_model(model.module)
        tp_group = getattr(getattr(model, "pg_collection", None), "tp", None)
        if self._cp_size > 1:
            self._cp_group = getattr(getattr(model, "pg_collection", None), "cp", None)
            if self._cp_group is None or self._cp_group.size() != self._cp_size:
                raise RuntimeError("Expected the configured Bridge context-parallel group for Action58 traces")
            self._cp_rank = self._cp_group.rank()
        if tp_group is not None:
            self._tp_rank = tp_group.rank()
            self._tp_size = tp_group.size()
        self.trace = self._trace_directory("trace") / f"dp_rank_{loader.dp_rank:05d}.jsonl"
        if self.resume_iteration is not None:
            truncate_trace(self.trace, expected, expected_slots=expected * loader.grad_accumulation)

        if self.router_metrics_interval:
            self._register_router_observers(model, loader.dp_rank, expected)
        model_params = list(model.named_parameters())
        host_master = None
        for name, module in model.named_modules():
            if (owner := getattr(module, "_host_engram_owner", None)) is not None:
                host_master = owner.master
                model_params.append((f"{name}.weight", host_master))
                break
        selected = {name: parameter.numel() for name, parameter in model_params if parameter.requires_grad}
        frozen = {name: parameter.numel() for name, parameter in model_params if not parameter.requires_grad}
        name = f"parameters_dp_rank_{loader.dp_rank:05d}"
        if self._cp_rank:
            name += f"_cp_rank_{self._cp_rank:05d}"
        if self._tp_rank:
            name += f"_tp_rank_{self._tp_rank:05d}"
        audit = self.out / f"{name}.json"
        parameter_counts = {
            "trainable": selected, "trainable_elements": sum(selected.values()),
            "frozen": frozen, "frozen_elements": sum(frozen.values()),
        }
        if sharded := [param for _, param in model_params if isinstance(param, DTensor)]:
            parameter_counts["sharded_global_elements"] = sum(param.numel() for param in sharded)
            parameter_counts["sharded_local_elements"] = sum(param.to_local().numel() for param in sharded)
        audit.write_text(json.dumps(parameter_counts, indent=2) + "\n")
        if hasattr(model, "vision_model"):
            model.vision_model.register_forward_pre_hook(self._observe_vision)
        for name, parameter in model_params:
            if parameter.requires_grad and name.endswith(".ngram_embedding.weight"):
                self._engram = _EngramRowsProbe(name, parameter, context.optimizer)
                if parameter is host_master:
                    self._engram.weight_source = "fp32_master"
                model.get_submodule(name.removesuffix(".weight"))._observe_training_rows = self._engram.observe_rows
                break
        probes = {
            "attention": lambda name, p: p.requires_grad and name.startswith("language_model.") and ".self_attention." in name,
            "expert": lambda name, p: p.requires_grad and ".mlp.experts." in name,
            "final_norm": lambda name, p: p.requires_grad and ".decoder.final_norm." in name,
            "gdn": lambda name, p: p.requires_grad and name.startswith("language_model.") and ".self_attention.in_proj." in name,
            "dense_mlp": lambda name, p: p.requires_grad and name.startswith("language_model.") and ".mlp.linear_fc1." in name,
            "input_embedding": lambda name, p: p.requires_grad and ".word_embeddings." in name,
            "language_head": lambda name, p: p.requires_grad and ".output_layer." in name,
            "vision": lambda name, p: p.requires_grad and name.startswith("vision_model."),
            "vision_merger": lambda name, p: p.requires_grad and name.startswith("vision_model.merger."),
            "frozen_vision": lambda name, p: not p.requires_grad and name.startswith("vision_model."),
        }
        probes["last_attention"] = probes["attention"]
        for group, select in probes.items():
            params = reversed(model_params) if group == "last_attention" else model_params
            for name, parameter in params:
                if parameter.ndim >= 2 and select(name, parameter):
                    sample = _sample_tensor(parameter)
                    if sample.numel():
                        self.param_probes[group] = (name, parameter, sample)
                        break

    def _observe_vision(self, _module, _args):
        self.vision_forwards += 1

    def _register_router_observers(self, model, rank: int, expected: int) -> None:
        from megatron.core.transformer.moe.router import TopKRouter

        routers = {}
        flash = getattr(self.runtime, "update_buffer", None) is not None
        for path, module in model.named_modules():
            if not isinstance(module, TopKRouter):
                continue
            if flash:
                mtp = re.search(r"(?:^|\.)mtp\.decoder\.layers\.(\d+)\.mlp\.router$", path)
                trunk = re.search(r"(?:^|\.)language_model\.decoder\.layers\.(\d+)\.mlp\.router$", path)
                if mtp:
                    layer = f"mtp.{mtp.group(1)}"
                elif trunk:
                    layer = f"trunk.{trunk.group(1)}"
                else:
                    raise RuntimeError(f"Unexpected Flash-Next router module path {path}")
                if layer in routers:
                    raise RuntimeError(f"Duplicate Flash-Next router identity {layer}")
            else:
                layer = module.layer_number
                if type(layer) is not int or layer < 1 or layer in routers:
                    raise RuntimeError("Router metrics require distinct positive decoder layer numbers")
            if module.config.moe_pad_expert_input_to_capacity:
                raise RuntimeError("Router metrics require unpadded expert assignments")
            routers[layer] = module
        if not routers:
            raise RuntimeError("Router metrics enabled but no native TopKRouter modules were found")
        if flash:
            identities = [*(f"trunk.{i}" for i in range(48)), "mtp.0"]
            if set(routers) != set(identities):
                raise RuntimeError("Flash-Next router metrics require all 48 trunk layers and mtp.0")
            routers = {key: routers[key] for key in identities}
        else:
            routers = dict(sorted(routers.items()))
        self.router_trace = self._trace_directory("router_metrics") / f"dp_rank_{rank:05d}.jsonl"
        if self.resume_iteration is not None:
            truncate_trace(self.router_trace, expected, expected_slots=expected // self.router_metrics_interval)
        self.router_trace.touch(exist_ok=True)
        self._router_topk = {layer: module.topk for layer, module in routers.items()}
        self._router_keys = {module: layer for layer, module in routers.items()}
        self._router_hooks = [module.register_forward_hook(self._count_routes, with_kwargs=True)
                               for module in routers.values()]

    def _count_routes(self, module, args, kwargs, output):
        if not self._observe_routers or is_activation_recomputing():
            return
        padding_mask = args[1] if len(args) > 1 else kwargs.get("padding_mask")
        _, routing_map = output
        experts = module.config.num_moe_experts
        if padding_mask is not None or not isinstance(routing_map, torch.Tensor) or routing_map.ndim != 2:
            raise RuntimeError("Router metrics require dispatch assignments for all physical positions")
        if routing_map.dtype == torch.bool and routing_map.shape[1] == experts:
            counts = routing_map.sum(dim=0, dtype=torch.int64)
        elif routing_map.dtype in (torch.int32, torch.int64) and routing_map.shape[1] == module.topk:
            # Flex dispatch returns top-k expert IDs, with -1 for an omitted assignment.
            indices = routing_map.flatten().long()
            counts = torch.zeros(experts, dtype=torch.int64, device=indices.device)
            counts.scatter_add_(0, indices.clamp_min(0), indices.ge(0).long())
        else:
            raise RuntimeError("Router metrics require a Boolean dispatch map or compact top-k expert IDs")
        layer = self._router_keys[module]
        buffer = getattr(self.runtime, "update_buffer", None)
        if buffer is None:
            self._router_counts[layer].append((routing_map.shape[0], counts))
            return
        slot = len(self._router_counts[layer])
        if slot >= buffer.cursor or slot >= len(buffer.batches):
            raise RuntimeError(f"Unexpected router invocation for {layer}")
        batch = buffer.batches[slot]
        physical, real = batch.input_ids.shape[1], batch.lengths.physical
        if routing_map.shape[0] != physical or not 0 <= real <= physical:
            raise RuntimeError(f"Router token geometry differs from staged batch for {layer}")
        useful = torch.arange(physical, device=routing_map.device) < real
        if layer == "mtp.0":
            segments = batch.segment_lengths or (real, physical - real)
            offset = 0
            for length in segments:
                end = offset + length
                if offset < real < end:
                    raise RuntimeError("Real tokens must end at a document boundary")
                if length and end <= real:
                    useful[end - 1] = False
                offset = end
            if offset != physical:
                raise RuntimeError("Segments do not cover the physical sequence")
        selected = routing_map[useful]
        useful_assignments = (selected.sum(dtype=torch.int64) if selected.dtype == torch.bool
                              else selected.ge(0).sum(dtype=torch.int64))
        self._router_counts[layer].append((routing_map.shape[0], counts,
                                           useful.sum(dtype=torch.int64), useful_assignments))

    def _router_record(self, loader, iteration: int) -> dict:
        expected_lengths = [record.trace.get("physical_sequence_length", record.trace["sequence_length"])
                            // self._tp_size for record in loader.pending]
        ga = loader.grad_accumulation
        if len(expected_lengths) != ga or any(
            [entry[0] for entry in microbatches] != expected_lengths
            for microbatches in self._router_counts.values()
        ):
            loader.abort()
            raise RuntimeError("Router calls or token lengths disagree with delivered microbatches")

        tokens = sum(expected_lengths)
        counts = torch.stack([
            entry[1] for microbatches in self._router_counts.values() for entry in microbatches
        ]).reshape(len(self._router_topk), ga, -1).sum(dim=1).cpu().tolist()
        layers = []
        for (layer, topk), expert_counts in zip(self._router_topk.items(), counts, strict=True):
            expected, actual = tokens * topk, sum(expert_counts)
            if actual > expected:
                loader.abort()
                raise RuntimeError(f"Router layer {layer} produced too many expert assignments")
            entry = {
                "layer": layer, "tokens": tokens, "topk": topk, "expert_counts": expert_counts,
                "expected_assignments": expected, "actual_assignments": actual,
                "omitted_assignments": expected - actual,
            }
            if isinstance(layer, str):
                microbatches = self._router_counts[layer]
                useful_tokens, useful_assignments = torch.stack([
                    torch.stack((item[2], item[3])) for item in microbatches
                ]).sum(dim=0).cpu().tolist()
                if actual != expected or useful_assignments != useful_tokens * topk:
                    loader.abort()
                    raise RuntimeError(f"Flash-Next router {layer} omitted expert assignments")
                entry.update(useful_tokens=useful_tokens, useful_assignments=useful_assignments)
            layers.append(entry)
        return {
            "iteration": iteration, "rank": loader.dp_rank,
            # The truncator requires a contiguous index within this sampled trace.
            "global_id": iteration // self.router_metrics_interval - 1,
            "first_global_slot": (iteration - 1) * ga, "microbatches": ga, "layers": layers,
        }

    def on_train_step_start(self, context):
        self.learning_rate = max(float(group["lr"]) for group in context.optimizer.param_groups)
        if self.telemetry is not None and self.telemetry.enabled:
            self.telemetry.begin_step()
            self._telemetry_step_started = time.perf_counter()
        self.vision_forwards = 0
        if self._engram is not None:
            self._engram.reset()
        if self.loss_reports is not None:
            self.loss_reports.clear()
        if self.auxiliary_reports is not None:
            self.auxiliary_reports.clear()
        if self.router_metrics_interval:
            iteration = context.train_state.iteration + 1
            self._observe_routers = iteration % self.router_metrics_interval == 0
            self._router_counts = {layer: [] for layer in self._router_topk} if self._observe_routers else {}
        buffer = getattr(self.runtime, "update_buffer", None)
        if buffer is not None:
            if buffer.loader is not self.runtime.loader:
                raise RuntimeError("Update buffer and runtime refer to different loaders")
            buffer.begin_update()

    def on_train_step_end(self, context):
        loader = self.runtime.loader
        if context.skipped_iter or not context.loss_dict or "lm loss" not in context.loss_dict:
            loader.abort()
            raise RuntimeError("Megatron failed to complete an optimizer update")
        loss = float(context.loss_dict["lm loss"].item())
        grad_norm = float(context.grad_norm) if context.grad_norm is not None else None
        if not math.isfinite(loss) or (grad_norm is not None and not math.isfinite(grad_norm)):
            loader.abort()
            raise RuntimeError("Non-finite loss or gradient norm")
        # The pinned callback runs before Megatron increments its iteration counter.
        iteration = context.train_state.iteration + 1
        observations = {}
        for group, (name, parameter, previous) in self.param_probes.items():
            current = _sample_tensor(parameter)
            grad = getattr(parameter, "main_grad", parameter.grad) if parameter.requires_grad else None
            grad_sample = _sample_tensor(grad) if grad is not None else None
            observations[group] = {
                "name": name,
                "changed_values": int(torch.count_nonzero(current != previous)),
                "sampled_values": current.numel(),
                "sample_sha256": hashlib.sha256(current.numpy().tobytes()).hexdigest(),
                "grad_max_abs": float(grad_sample.abs().max()) if grad_sample is not None and grad_sample.numel() else None,
            }
            self.param_probes[group] = (name, parameter, current)
        if self._engram is not None:
            observations["engram"] = self._engram.result()
        if observations.get("frozen_vision", {}).get("changed_values", 0):
            loader.abort()
            raise RuntimeError("Frozen vision parameters changed during the optimizer update")
        expected_vision = 0 if self.text_only else loader.grad_accumulation
        if self.param_probes and self.vision_forwards != expected_vision:
            loader.abort()
            raise RuntimeError(
                "Vision forward count differs from the delivered multimodal microbatches "
                f"(observed {self.vision_forwards}, expected {expected_vision})"
            )
        reduced_counts = None
        local_loss = [{} for _ in loader.pending]
        if self.loss_reports is not None:
            if len(self.loss_reports) != len(loader.pending):
                loader.abort()
                raise RuntimeError("Native loss reports differ from the delivered microbatch count")
            reports = torch.stack(self.loss_reports)
            if self._cp_group is not None:
                # The pack belongs to one DP owner. Combine its lane-local detached
                # statistics once per update, leaving native loss and gradient reductions intact.
                reports = reports.detach()
                dist.all_reduce(reports, group=self._cp_group)
            values = reports.cpu().tolist()
            if getattr(loader, "pack_layout", None) is not None:
                counts = (self.telemetry.local_counts([record.to_record() for record in loader.pending])
                          if self.telemetry is not None and self.telemetry.enabled else None)
                values, reduced_counts = loader.pack_layout.route_loss(values, self.telemetry, counts)
            for report, record, (loss_sum, tokens) in zip(local_loss, loader.pending, values, strict=True):
                if int(tokens) != record.trace["supervised_tokens"] or not math.isfinite(loss_sum):
                    loader.abort()
                    raise RuntimeError("Native microbatch loss disagrees with the supervised batch")
                report.update(local_loss_sum=loss_sum, local_loss_tokens=int(tokens))
        if getattr(loader, "pack_layout", None) is not None:
            for report, (rank, slot) in zip(local_loss, loader.pack_layout.execution_for_owner(), strict=True):
                report.update(execution_rank=rank, execution_microbatch=slot)
        if self.auxiliary_reports is not None:
            from .flash_next.update_batch import batch_loss_counts

            buffer = getattr(self.runtime, "update_buffer", None)
            if (buffer is None or buffer.loader is not loader
                    or len(self.auxiliary_reports) != len(loader.pending)
                    or len(buffer.batches) != len(loader.pending)):
                loader.abort()
                raise RuntimeError("Auxiliary loss reports differ from the staged microbatch count")
            for report, record, batch, auxiliary in zip(local_loss, loader.pending, buffer.batches,
                                                         self.auxiliary_reports, strict=True):
                try:
                    counts = batch_loss_counts(batch)
                    mtp_tokens = auxiliary["mtp_tokens"]
                    qsa_queries = tuple(auxiliary["qsa_queries"])
                    sums = (auxiliary["mtp_sum"], *auxiliary["qsa_sums"])
                    if (counts.ce != record.trace["supervised_tokens"] or type(mtp_tokens) is not int
                            or any(type(count) is not int for count in qsa_queries)
                            or mtp_tokens != counts.mtp or qsa_queries != counts.qsa
                            or len(sums) != len(counts.qsa) + 1
                            or any(not isinstance(value, torch.Tensor) or value.numel() != 1 for value in sums)):
                        raise ValueError("Auxiliary loss count or shape differs from the staged batch")
                    values = torch.stack([value.detach().float().reshape(()) for value in sums]).cpu().tolist()
                    if not all(math.isfinite(value) for value in values):
                        raise ValueError("Auxiliary loss contains a non-finite value")
                except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                    loader.abort()
                    raise RuntimeError("Invalid auxiliary loss report") from exc
                report.update(mtp_loss_sum=values[0], mtp_loss_tokens=mtp_tokens,
                              qsa_loss_sums=values[1:], qsa_loss_queries=list(qsa_queries))
        router_record = self._router_record(loader, iteration) if self._observe_routers else None
        self._observe_routers = False
        self._router_counts.clear()
        buffer = getattr(self.runtime, "update_buffer", None)
        if buffer is not None and (buffer.loader is not loader or buffer.global_counts is None
                                   or buffer.cursor != buffer.accumulation):
            loader.abort()
            raise RuntimeError("Cannot commit an incomplete staged update")
        records = loader.commit_update(iteration)
        if buffer is not None:
            buffer.finish_update()
        telemetry_rows = []
        compile_metrics = {}
        if os.getenv("QWEN_SFT_COMPILE_STATS") == "1":
            from torch._dynamo.utils import counters

            # Snapshots are cumulative for this rank. Step differences reveal new
            # Dynamo graphs during steady training without synchronizing the GPU.
            compile_metrics["dynamo_counters"] = {
                "frames_total": counters["frames"]["total"],
                "frames_ok": counters["frames"]["ok"],
                "calls_captured": counters["stats"]["calls_captured"],
                "unique_graphs": counters["stats"]["unique_graphs"],
                "graph_breaks": sum(counters["graph_break"].values()),
            }
            memory = torch.cuda.memory_stats()
            compile_metrics["cuda_alloc_retries"] = memory.get("num_alloc_retries")
            compile_metrics["cuda_ooms"] = memory.get("num_ooms")
        with self.trace.open("a") as stream:
            for record, report in zip(records, local_loss, strict=True):
                metadata = record.to_record()
                metadata.update(report)
                metadata.update(iteration=iteration, lr=self.learning_rate, loss=loss,
                                optimizer_step=iteration, grad_norm=grad_norm,
                                vision_forwards=self.vision_forwards, parameter_probes=observations,
                                cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                                cuda_peak_reserved=torch.cuda.max_memory_reserved(), **compile_metrics)
                if self.telemetry is not None and self.telemetry.enabled:
                    telemetry_rows.append(metadata)
                stream.write(json.dumps(metadata, allow_nan=False) + "\n")
        if router_record is not None:
            with self.router_trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(router_record, allow_nan=False) + "\n")
        if self.telemetry is not None and self.telemetry.enabled:
            self._record_telemetry(loader, iteration, loss, grad_norm, telemetry_rows, reduced_counts)

    def _record_telemetry(self, loader, iteration, loss, grad_norm, rows, counts=None):
        telemetry = self.telemetry
        if counts is None:
            local_counts = telemetry.local_counts(rows) or {}
            keys = sorted(local_counts)
            try:
                world = dist.get_world_size()
            except Exception:
                world = 1
            replica = max(1, world // max(1, loader.dp_size))
            reduced = telemetry.reduce_stats([local_counts[key] for key in keys], replica)
            counts = {key: value for key, value in zip(keys, reduced, strict=True)}
        flops, breakdown = telemetry.flop_breakdown(counts)
        if telemetry.mfu_coefficients is not None:
            counts["vision_merge_tokens"] = counts.get("vision_patch_count", 0.0) // max(
                1, int(telemetry.mfu_coefficients["merge_unit"])
            )
        phases = telemetry.end_step()
        elapsed = (time.perf_counter() - self._telemetry_step_started
                   if self._telemetry_step_started is not None else 0.0)
        self._telemetry_step_started = None
        memory_allocated = memory_reserved = None
        memory_current_allocated = memory_current_reserved = None
        memory_free = memory_total = None
        if telemetry.rank == 0 and torch.cuda.is_available():
            memory_allocated = torch.cuda.max_memory_allocated() / 1024**3
            memory_reserved = torch.cuda.max_memory_reserved() / 1024**3
            memory_current_allocated = torch.cuda.memory_allocated() / 1024**3
            memory_current_reserved = torch.cuda.memory_reserved() / 1024**3
            free, total = torch.cuda.mem_get_info()
            memory_free, memory_total = free / 1024**3, total / 1024**3
        train = telemetry.snapshot.get("settings", {}).get("train", {})
        global_batch_size = train.get("global_batch_size")
        consumed_samples = (iteration * global_batch_size
                            if isinstance(global_batch_size, int) and not isinstance(global_batch_size, bool)
                            else None)
        telemetry.record_step(iteration, metrics_inputs={
            "loss": loss,
            "grad_norm": grad_norm,
            "learning_rate": self.learning_rate,
            "elapsed_seconds": elapsed,
            "physical_tokens": counts.get("physical_tokens", 0.0),
            "nonpadding_tokens": counts.get("tokens", 0.0),
            "supervised_tokens": counts.get("supervised_tokens", 0.0),
            "useful_flops": flops,
            "world_size": telemetry.world_size,
            "memory_allocated": memory_allocated,
            "memory_reserved": memory_reserved,
            "questions": counts.get("questions", 0.0),
            "consumed_samples": consumed_samples,
            "geometry": counts,
            "flop_breakdown": breakdown,
            "mfu_coefficients": telemetry.mfu_coefficients,
            "memory_current_allocated": memory_current_allocated,
            "memory_current_reserved": memory_current_reserved,
            "memory_free": memory_free,
            "memory_total": memory_total,
        }, phase_seconds=phases)

    def on_log(self, context):
        if self.telemetry is not None:
            self.telemetry.flush_step(context.elapsed_time_per_iteration,
                                      megatron_tflops_per_gpu=getattr(context, "throughput", None))

    def on_checkpoint_saved(self, context):
        loader = self.runtime.loader
        buffer = getattr(self.runtime, "update_buffer", None)
        iteration = context.durable_iteration
        state = buffer.save_state() if buffer is not None else loader.save_state()
        if state["iteration"] != iteration:
            raise RuntimeError("Durable model and committed loader iteration disagree")
        with self.trace.open("rb") as stream:
            os.fsync(stream.fileno())
        if self.router_trace is not None:
            with self.router_trace.open("rb") as stream:
                os.fsync(stream.fileno())
        dist.barrier()
        if dist.get_rank() == 0:
            folder = f"iter_{iteration:07d}"
            state_dir = self.out / "dataloader" / folder / "mp_rank_00"
            model_dir = self.out / "checkpoints" / folder
            rank_files = {rank: state_dir / f"train_dataloader_dprank{rank:03d}.pt"
                          for rank in range(loader.dp_size)}
            publish_completion(self.out, iteration, model_directory=model_dir,
                               rank_states=rank_files, dp_size=loader.dp_size)
        dist.barrier()

    def on_train_end(self, context):
        for hook in self._router_hooks:
            hook.remove()
        self._router_hooks.clear()
        if self.telemetry is not None:
            try:
                self.telemetry.flush_step()
            except ValueError:
                pass
