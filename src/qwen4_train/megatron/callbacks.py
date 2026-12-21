"""Tie native optimizer and durability events to the external loader."""

import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback

from qwen4_train.checkpoint import publish_completion, truncate_trace


def _sample_tensor(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.detach().reshape(-1)
    return flat[::max(1, flat.numel() // 256)][:256].to(device="cpu", dtype=torch.float32, copy=True)


class ActionTrainCallback(Callback):
    def __init__(self, runtime, out: Path, resume_iteration: int | None, *, loss_reports=None):
        self.runtime = runtime
        self.out = out
        self.resume_iteration = resume_iteration
        self.learning_rate = None
        self.trace = None
        self.loss_reports = loss_reports
        self.vision_forwards = 0
        self.param_probes = {}

    def on_train_start(self, context):
        loader = self.runtime.loader
        expected = self.resume_iteration or 0
        if context.train_state.iteration != expected or loader.save_state()["iteration"] != expected:
            raise RuntimeError("Model and loader disagree on the starting iteration")
        trace_dir = self.out / "trace"
        trace_dir.mkdir(exist_ok=True)
        self.trace = trace_dir / f"dp_rank_{loader.dp_rank:05d}.jsonl"
        if self.resume_iteration is not None:
            truncate_trace(self.trace, expected, expected_slots=expected * loader.grad_accumulation)

        model = unwrap_model(context.model)[0]
        model_params = list(model.named_parameters())
        selected = {name: parameter.numel() for name, parameter in model_params if parameter.requires_grad}
        audit = self.out / f"parameters_dp_rank_{loader.dp_rank:05d}.json"
        audit.write_text(json.dumps({
            "trainable": selected, "trainable_elements": sum(selected.values()),
            "frozen_elements": sum(param.numel() for _, param in model_params if not param.requires_grad),
        }, indent=2) + "\n")
        if hasattr(model, "vision_model"):
            model.vision_model.register_forward_pre_hook(self._observe_vision)
        probes = {
            "attention": lambda name, p: p.requires_grad and ".self_attention." in name,
            "expert": lambda name, p: p.requires_grad and ".mlp.experts." in name,
            "final_norm": lambda name, p: p.requires_grad and ".decoder.final_norm." in name,
            "frozen_vision": lambda name, p: not p.requires_grad and name.startswith("vision_model."),
        }
        for group, select in probes.items():
            match = next(((name, p) for name, p in model_params if p.ndim >= 2 and select(name, p)), None)
            if match is not None:
                name, parameter = match
                self.param_probes[group] = (name, parameter, _sample_tensor(parameter))

    def _observe_vision(self, _module, _args):
        self.vision_forwards += 1

    def on_train_step_start(self, context):
        self.learning_rate = max(float(group["lr"]) for group in context.optimizer.param_groups)
        self.vision_forwards = 0
        if self.loss_reports is not None:
            self.loss_reports.clear()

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
            observations[group] = {
                "name": name,
                "changed_values": int(torch.count_nonzero(current != previous)),
                "sampled_values": current.numel(),
                "sample_sha256": hashlib.sha256(current.numpy().tobytes()).hexdigest(),
                "grad_max_abs": float(_sample_tensor(grad).abs().max()) if grad is not None else None,
            }
            self.param_probes[group] = (name, parameter, current)
        if observations.get("frozen_vision", {}).get("changed_values", 0):
            loader.abort()
            raise RuntimeError("Frozen vision parameters changed during the optimizer update")
        if self.param_probes and self.vision_forwards != loader.grad_accumulation:
            loader.abort()
            raise RuntimeError("Vision forward count differs from the delivered multimodal microbatches")
        local_loss = [{} for _ in loader.pending]
        if self.loss_reports is not None:
            if len(self.loss_reports) != len(loader.pending):
                loader.abort()
                raise RuntimeError("Native loss reports differ from the delivered microbatch count")
            values = torch.stack(self.loss_reports).cpu().tolist()
            for report, record, (loss_sum, tokens) in zip(local_loss, loader.pending, values, strict=True):
                if int(tokens) != record.trace["supervised_tokens"] or not math.isfinite(loss_sum):
                    loader.abort()
                    raise RuntimeError("Native microbatch loss disagrees with the supervised batch")
                report.update(local_loss_sum=loss_sum, local_loss_tokens=int(tokens))
        records = loader.commit_update(iteration)
        with self.trace.open("a") as stream:
            for record, report in zip(records, local_loss, strict=True):
                metadata = record.to_record()
                metadata.update(report)
                metadata.update(iteration=iteration, lr=self.learning_rate, loss=loss,
                                optimizer_step=iteration, grad_norm=grad_norm,
                                vision_forwards=self.vision_forwards, parameter_probes=observations,
                                cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                                cuda_peak_reserved=torch.cuda.max_memory_reserved())
                stream.write(json.dumps(metadata, allow_nan=False) + "\n")

    def on_checkpoint_saved(self, context):
        loader = self.runtime.loader
        iteration = context.durable_iteration
        if loader.save_state()["iteration"] != iteration:
            raise RuntimeError("Durable model and committed loader iteration disagree")
        with self.trace.open("rb") as stream:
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
