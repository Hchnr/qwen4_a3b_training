"""Exercise native optimizer order and EP checkpoint ownership with CPU tensors."""

from functools import partial
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def test_host_engram_optimizer_chain_and_checkpoint(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("megatron.core.optimizer")
    src = str(Path(__file__).resolve().parents[2] / "src")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()), str(tmp_path),
    ], env={
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
    }, check=True, timeout=90)


def _run_distributed(directory):
    import torch
    import torch.distributed as dist
    from megatron.core import dist_checkpointing
    from megatron.core.optimizer import optimizer as native
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    from qwen_sft.megatron.host_engram_optimizer import HostEngramOptimizer, clip_host_engram_gradients

    dist.init_process_group("gloo")
    try:
        group = dist.group.WORLD
        rank = group.rank()
        config = OptimizerConfig(optimizer="adam", lr=0.025, min_lr=0.01, bf16=True, clip_grad=1.0)
        native_clip = native.clip_grad_by_total_norm_fp32
        host_clip = partial(clip_host_engram_gradients, native_clip)

        def build_child(seed):
            weight = (torch.arange(12).reshape(4, 3).float() / 7 + rank + seed).bfloat16()
            owner = SimpleNamespace(
                master=torch.nn.Parameter(torch.empty_like(weight, dtype=torch.float32)),
                gradient=torch.empty_like(weight, dtype=torch.float32),
                checkpoint_weight=weight,
            )
            child = HostEngramOptimizer(owner, config, ep_group=group, reduction_device="cpu")
            child.reload_model_params()
            return child

        children = [build_child(0), build_child(3)]
        references = [torch.nn.Parameter(child.owner.master.detach().clone()) for child in children]
        reference_optimizers = [
            torch.optim.AdamW([parameter], lr=config.lr, weight_decay=config.weight_decay,
                              betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_eps, fused=True)
            for parameter in references
        ]
        gradients = torch.arange(-5, 7).reshape(4, 3).float()

        def matched_step(multiplier):
            chain = native.ChainedOptimizer(children)
            chain.zero_grad()
            norms = []
            for index, (child, reference) in enumerate(zip(children, references, strict=True)):
                grad = gradients * (rank + index + 1) * multiplier
                child.owner.gradient.copy_(grad)
                reference.grad = grad.clone()
                norm_squared = torch.linalg.vector_norm(grad).square()
                dist.all_reduce(norm_squared)
                norms.append(norm_squared.sqrt())
            expected_norm = sum(norm.square() for norm in norms).double().sqrt()
            expected_scale = (torch.full_like(expected_norm, config.clip_grad)
                              / (expected_norm + 1.0e-6)).clamp_max(1).float()
            changed, norm, _ = chain.step()
            assert changed and torch.equal(norm, expected_norm)
            for child, reference, optimizer in zip(children, references, reference_optimizers, strict=True):
                reference.grad.mul_(expected_scale)
                optimizer.step()
                assert torch.equal(child.owner.master, reference)
                for field in ("step", "exp_avg", "exp_avg_sq"):
                    assert torch.equal(child.optimizer.state[child.owner.master][field], optimizer.state[reference][field])

        with patch.object(native, "clip_grad_by_total_norm_fp32", host_clip):
            matched_step(0.4)
            matched_step(0.0)
            chain = native.ChainedOptimizer(children)
            chain.zero_grad()
            if rank == 1:
                children[0].owner.gradient[0, 0] = torch.inf
            assert chain.step() == (False, None, None)
            assert all(child.param_groups[0]["step"] == 2 for child in children)

            checkpoint = directory / "host-engram"
            if rank == 0:
                checkpoint.mkdir()
            dist.barrier()
            child = children[0]
            sharded = child.sharded_state_dict({})
            assert sharded["master_param"].global_shape == (8, 3)
            assert sharded["master_param"].global_offset == (rank * 4, 0)
            dist_checkpointing.save({"optimizer": sharded}, checkpoint)
            restored = build_child(7)
            loaded = dist_checkpointing.load(
                {"optimizer": restored.sharded_state_dict({}, is_loading=True)}, checkpoint,
            )
            restored.load_state_dict(loaded["optimizer"])
            assert torch.equal(restored.owner.master, child.owner.master)
            children[0] = restored
            matched_step(-0.3)

            schedule = OptimizerParamScheduler(
                native.ChainedOptimizer(children), init_lr=config.lr,
                max_lr=config.lr, min_lr=config.min_lr, lr_warmup_steps=0, lr_decay_steps=10,
                lr_decay_style="linear", start_wd=0.0, end_wd=0.2, wd_incr_steps=10, wd_incr_style="linear",
            )
            schedule.step(5)
            for tuned in children:
                assert tuned.param_groups[0]["lr"] == pytest.approx(0.0175)
                assert tuned.param_groups[0]["weight_decay"] == pytest.approx(0.1)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed(Path(sys.argv[1]))
