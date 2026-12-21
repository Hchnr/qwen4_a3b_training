"""Tie native optimizer and durability events to the external loader."""

import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.training.callbacks import Callback
from megatron.training.utils import unwrap_model

from qwen4_train.checkpoint import publish_completion, truncate_trace


class ActionTrainCallback(Callback):
    def __init__(self, runtime, out: Path, resume_iteration: int | None):
        self.runtime = runtime
        self.out = out
        self.resume_iteration = resume_iteration
        self.learning_rate = None
        self.trace = None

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

    def on_train_step_start(self, context):
        self.learning_rate = max(float(group["lr"]) for group in context.optimizer.param_groups)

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
        records = loader.commit_update(iteration)
        with self.trace.open("a") as stream:
            for record in records:
                metadata = record.to_record()
                metadata.update(iteration=iteration, lr=self.learning_rate, loss=loss,
                                optimizer_step=iteration, grad_norm=grad_norm,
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
