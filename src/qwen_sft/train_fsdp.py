"""Run the fixed Action58 benchmark with official Qwen4 and PyTorch FSDP2."""

import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

from qwen_sft.config import load_run_settings


def learning_rate(train, completed_updates):
    if completed_updates < train.warmup_iters:
        return train.lr * completed_updates / train.warmup_iters
    progress = (completed_updates - train.warmup_iters) / (train.train_iters - train.warmup_iters)
    return train.min_lr + (train.lr - train.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def _timestamp():
    return datetime.now().isoformat(sep=" ", timespec="microseconds")


def _clip_sharded_gradients(parameters, limit, torch, dist):
    from torch.distributed.tensor import DTensor, Shard

    local_grads = []
    squared_norm = torch.zeros((), device=parameters[0].device)
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        if not isinstance(gradient, DTensor) or len(gradient.placements) != 1 or not isinstance(gradient.placements[0], Shard):
            raise RuntimeError("FSDP2 gradient norm requires exactly one dimension of disjoint parameter shards")
        local = gradient.to_local()
        local_grads.append(local)
        squared_norm += local.float().square().sum()
    dist.all_reduce(squared_norm)
    norm = squared_norm.sqrt()
    if not math.isfinite(float(norm)):
        raise RuntimeError("Non-finite FSDP2 gradient norm")
    factor = (limit / (norm + 1e-6)).clamp(max=1)
    for gradient in local_grads:
        gradient.mul_(factor)
    return float(norm)


def _answer_loss(model, batch, device, torch):
    from qwen_sft.sft.conversation import IMAGE_TOKEN_ID

    tokens = batch.input_ids.to(device)
    labels, mask = batch.labels.to(device), batch.loss_mask.to(device).bool()
    result = model(input_ids=tokens, pixel_values=batch.pixel_values.to(device=device, dtype=torch.bfloat16),
                   image_grid_thw=batch.image_grid_thw.to(device),
                   mm_token_type_ids=(tokens == IMAGE_TOKEN_ID).int(), use_cache=False)
    # Action58 already shifted these labels. Use the full vocabulary and only answer positions.
    return torch.nn.functional.cross_entropy(result.logits[mask].float(), labels[mask], reduction="sum")


def _sample(parameter, torch):
    local = parameter.detach().to_local().reshape(-1)
    return local[::max(1, local.numel() // 256)][:256].to(device="cpu", dtype=torch.float32, copy=True)


def _probes(named, torch):
    rules = (
        ("attention", True, ".self_attn."), ("expert", True, ".mlp.experts."),
        ("final_norm", True, ".hyper_connection_mixer."), ("frozen_vision", False, "model.visual."),
        ("frozen_ple", False, ".ngram_embedding.buckets."),
    )
    result = {}
    for group, requires_grad, path in rules:
        name, parameter = next((name, p) for name, p in named
                               if p.requires_grad == requires_grad and p.ndim >= 2 and path in name)
        result[group] = (name, parameter, _sample(parameter, torch))
    return result


def _save(out, step, model, optimizer, loader, torch, dist):
    from torch.distributed.checkpoint import save
    from torch.distributed.checkpoint.state_dict import get_state_dict

    from qwen_sft.checkpoint import publish_completion

    folder = f"iter_{step:07d}"
    model_dir = out / "checkpoints" / folder
    loader_dir = out / "dataloader" / folder
    rank = loader.dp_rank
    if rank == 0:
        loader_dir.mkdir(parents=True)
        print(f"[{_timestamp()}] saving checkpoint at iteration {step:>7} to {model_dir.parent}", flush=True)
    dist.barrier()
    model_state, optim_state = get_state_dict(model, optimizer)
    save({"model": model_state, "optimizer": optim_state, "iteration": step}, checkpoint_id=model_dir)
    torch.save({"dataloader_state_dict": loader.save_state(), "rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state()}, loader_dir / f"rank_{rank:05d}.pt")
    with (out / "trace" / f"dp_rank_{rank:05d}.jsonl").open("rb") as stream:
        os.fsync(stream.fileno())
    dist.barrier()
    if rank == 0:
        publish_completion(out, step, model_directory=model_dir, dp_size=loader.dp_size,
                           rank_states={index: loader_dir / f"rank_{index:05d}.pt" for index in range(loader.dp_size)})
        print(f"[{_timestamp()}] successfully saved checkpoint from iteration {step:>7} to {model_dir.parent}", flush=True)
    dist.barrier()


def _run(args, settings, device, torch, dist):
    from torch.distributed.tensor import DTensor, Shard

    from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
    from qwen_sft.fsdp_model import load_fsdp_qwen4
    from qwen_sft.telemetry import TrainingTelemetry, raw_trace_counts, step_metrics
    from qwen_sft.train import _run_snapshot

    rank, world = dist.get_rank(), dist.get_world_size()
    train = settings.train
    ga = settings.gradient_accumulation(world)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "trace").mkdir()
        snapshot = _run_snapshot(settings, world)
        snapshot.pop("megatron_revision")
        snapshot["backend"] = "torch_fsdp2"
        (args.out / "run_config.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    dist.barrier()
    telemetry_snapshot = json.loads((args.out / "run_config.json").read_text(encoding="utf-8"))
    torch.manual_seed(settings.data.seed)
    model = load_fsdp_qwen4(Path(settings.model.hf_path), device=device)
    model.train()
    named = list(model.named_parameters())
    parameters = [param for _, param in named if param.requires_grad]
    if not parameters or any(not isinstance(param, DTensor) or len(param.placements) != 1
                             or not isinstance(param.placements[0], Shard) for _, param in named):
        raise RuntimeError("The FSDP2 benchmark requires disjoint shards of all Qwen4 parameters")
    decay = [param for name, param in named if param.requires_grad and param.ndim != 1 and not name.endswith(".bias")]
    no_decay = [param for name, param in named if param.requires_grad and (param.ndim == 1 or name.endswith(".bias"))]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                                  lr=train.lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)

    def stats(these):
        return {"global_elements": sum(p.numel() for p in these),
                "local_elements": sum(p.to_local().numel() for p in these),
                "dtypes": sorted({str(p.dtype) for p in these})}

    (args.out / f"sharding_dp_rank_{rank:05d}.json").write_text(json.dumps({
        "parameters": stats([param for _, param in named]), "trainable": stats(parameters),
        "trainable_parameters": {name: list(param.shape) for name, param in named if param.requires_grad},
    }, indent=2) + "\n")
    probes = _probes(named, torch)
    changed = dict.fromkeys(probes, 0)
    vision_forwards = 0

    def count_vision(_module, _inputs):
        nonlocal vision_forwards
        vision_forwards += 1

    vision_hook = model.model.visual.register_forward_pre_hook(count_vision)
    runtime = LoaderRuntime()
    telemetry = TrainingTelemetry(args.out, telemetry_snapshot, rank=rank)
    try:
        loader = build_action58_loader(settings, runtime, dp_group=dist.group.WORLD)
        path = args.out / "trace" / f"dp_rank_{rank:05d}.jsonl"
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            print(f"[before the start of training step] datetime: {_timestamp()}", flush=True)
        for step in range(1, train.train_iters + 1):
            start = time.perf_counter()
            telemetry.begin_step()
            vision_forwards = 0
            lr = learning_rate(train, step - 1)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with telemetry.track("dataloader_next"):
                batches = [next(loader) for _ in range(ga)]
            token_count = torch.tensor(sum(batch.lengths.answer for batch in batches), device=device)
            dist.all_reduce(token_count)
            if int(token_count) < 1:
                raise RuntimeError("Expected supervised answer tokens on this update")
            local_losses = []
            with telemetry.track("forward_backward"):
                for index, batch in enumerate(batches):
                    model.set_requires_gradient_sync(index == ga - 1)
                    loss = _answer_loss(model, batch, device, torch)
                    local_losses.append(loss.detach())
                    (loss / token_count).backward()
            local_losses = torch.stack(local_losses)
            total_loss = local_losses.sum()
            dist.all_reduce(total_loss)
            ce = float(total_loss / token_count)
            with telemetry.track("grad_clip"):
                grad_norm = _clip_sharded_gradients(parameters, train.clip_grad, torch, dist)
            if not math.isfinite(ce) or vision_forwards != ga:
                raise RuntimeError("Expected finite loss and one vision forward per microbatch")
            with telemetry.track("optimizer_step"):
                optimizer.step()
            observed = {}
            with telemetry.track("parameter_probe"):
                for name, (parameter_name, parameter, previous) in probes.items():
                    current = _sample(parameter, torch)
                    delta = int(torch.count_nonzero(current != previous))
                    if name.startswith("frozen_") and delta:
                        raise RuntimeError(f"Frozen parameter sample changed for {parameter_name}")
                    changed[name] += delta
                    probes[name] = (parameter_name, parameter, current)
                    observed[name] = {"name": parameter_name, "sampled_values": current.numel(), "changed_values": delta}
            with telemetry.track("commit_update"):
                records = loader.commit_update(step)
            with telemetry.track("trace_write"):
                trace_rows = []
                with path.open("a", encoding="utf-8") as stream:
                    for record, loss_sum in zip(records, local_losses.cpu().tolist(), strict=True):
                        trace = record.to_record()
                        trace.update(iteration=step, optimizer_step=step, lr=lr, loss=ce, grad_norm=grad_norm,
                                     vision_forwards=vision_forwards, parameter_probes=observed,
                                     local_loss_sum=loss_sum, local_loss_tokens=trace["supervised_tokens"],
                                     cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                                     cuda_peak_reserved=torch.cuda.max_memory_reserved())
                        trace_rows.append(trace)
                        stream.write(json.dumps(trace, allow_nan=False) + "\n")
            torch.cuda.synchronize()
            elapsed = torch.tensor(1000 * (time.perf_counter() - start), device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            phases = telemetry.end_step()
            if telemetry.enabled:
                local_counts = raw_trace_counts(trace_rows)
                keys = sorted(local_counts)
                count_tensor = torch.tensor([local_counts[key] for key in keys], dtype=torch.float64, device=device)
                dist.all_reduce(count_tensor)
                global_counts = dict(zip(keys, count_tensor.cpu().tolist(), strict=True))
            if rank == 0 and telemetry.enabled:
                free_memory, total_memory = torch.cuda.mem_get_info()
                metrics = step_metrics(
                    loss=ce, grad_norm=grad_norm, learning_rate=lr, elapsed_seconds=float(elapsed) / 1000,
                    physical_tokens=global_counts.get("physical_tokens", 0.0),
                    nonpadding_tokens=global_counts.get("tokens", 0.0),
                    supervised_tokens=float(token_count), world_size=world,
                    memory_allocated=torch.cuda.max_memory_allocated() / 1024**3,
                    memory_reserved=torch.cuda.max_memory_reserved() / 1024**3,
                    consumed_samples=step * train.global_batch_size,
                    geometry=global_counts, questions=global_counts.get("questions"),
                    memory_current_allocated=torch.cuda.memory_allocated() / 1024**3,
                    memory_current_reserved=torch.cuda.memory_reserved() / 1024**3,
                    memory_free=free_memory / 1024**3, memory_total=total_memory / 1024**3,
                )
                telemetry.log_step(step, metrics, phase_seconds=phases)
            if rank == 0:
                print(f"[{_timestamp()}] iteration {step:>8}/{train.train_iters:>8} | "
                      f"consumed samples: {step * train.global_batch_size:>12} | "
                      f"elapsed time per iteration (ms): {float(elapsed):.1f} | learning rate: {lr:.6E} | "
                      f"global batch size: {train.global_batch_size} | lm loss: {ce:.6E} | grad norm: {grad_norm:.3f} | "
                      "number of skipped iterations:   0 | number of nan iterations:   0 |", flush=True)
            if step < train.train_iters and step % train.save_interval == 0:
                _save(args.out, step, model, optimizer, loader, torch, dist)
        observed_changes = torch.tensor(list(changed.values()), device=device)
        dist.all_reduce(observed_changes)
        changed = dict(zip(changed, observed_changes.tolist(), strict=True))
        if not all(changed[name] for name in ("attention", "expert", "final_norm")):
            raise RuntimeError(f"Expected observed updates to all trainable sample groups, got {changed}")
        if rank == 0:
            (args.out / "parameter_updates.json").write_text(json.dumps(changed, indent=2) + "\n")
        _save(args.out, train.train_iters, model, optimizer, loader, torch, dist)
        if rank == 0:
            print(f"[after training is done] datetime: {_timestamp()}", flush=True)
    finally:
        telemetry.close()
        vision_hook.remove()
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    settings = load_run_settings(args.config)
    if (settings.parallel.ep != 1 or settings.parallel.tp != 1 or settings.parallel.megatron_fsdp
            or settings.train.router_metrics_interval):
        parser.error("PyTorch FSDP2 requires EP=TP=1 with Megatron FSDP and native router metrics disabled")
    if (settings.model.trainable != "last_block" or settings.train.compile or settings.train.te_fused_cross_entropy
            or settings.train.optimizer_cpu_offload or settings.sft.packing):
        parser.error("Full SFT, compile, fused cross entropy, CPU optimizer offload and packing require native Megatron")
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        parser.error("Launch the eight-GPU benchmark with torchrun --nproc-per-node=8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["USE_HUB_KERNELS"] = "0"
    import torch
    import torch.distributed as dist

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))
    try:
        _run(args, settings, device, torch, dist)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
