"""Exercise native optimizer order and EP checkpoint ownership with CPU tensors."""

from functools import partial
import os
from pathlib import Path
import subprocess
import sys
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

    from qwen_sft.megatron.host_engram import HostEngramOwner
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
            owner = HostEngramOwner(weight)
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
        first_batches = (torch.tensor([0, 1, 1]), torch.tensor([1, 2, 0, 1]))
        empty_batch = (torch.empty(0, dtype=torch.int64),)
        resumed_batches = (torch.tensor([2, 2, 1]), torch.tensor([2, 1, 1]))

        def matched_step(multiplier, batches):
            chain = native.ChainedOptimizer(children)
            chain.zero_grad()
            norms = []
            for index, (child, reference) in enumerate(zip(children, references, strict=True)):
                assert not torch.count_nonzero(child.owner.gradient)
                reference.grad = torch.zeros_like(reference)
                for requests in batches:
                    grad = torch.arange(requests.numel() * 3).reshape(-1, 3)
                    grad = ((grad - 3) * (rank + index + 1) * multiplier).bfloat16()
                    child.owner.lookup(requests).backward(grad)
                    dense = reference.detach().bfloat16().requires_grad_()
                    torch.nn.functional.embedding(requests, dense).backward(grad)
                    reference.grad.add_(dense.grad.float())
                assert torch.equal(child.owner.gradient, reference.grad)
                assert child.owner.touched_gradient().shape[0] == torch.cat(batches).unique().numel()
                child.owner.scale_gradients(0.125)
                reference.grad.mul_(0.125)
                assert torch.equal(child.owner.gradient, reference.grad)
                grad = reference.grad
                norm_squared = torch.linalg.vector_norm(grad).square()
                dist.all_reduce(norm_squared)
                norms.append(norm_squared.sqrt())
            expected_norm = sum(norm.square() for norm in norms).double().sqrt()
            expected_scale = (torch.full_like(expected_norm, config.clip_grad)
                              / (expected_norm + 1.0e-6)).clamp_max(1).float()
            changed, norm, _ = chain.step()
            assert changed
            torch.testing.assert_close(norm, expected_norm, rtol=1e-6, atol=1e-7)
            for child, reference, optimizer in zip(children, references, reference_optimizers, strict=True):
                untouched_before = reference[3].detach().clone()
                reference.grad.mul_(expected_scale)
                optimizer.step()
                torch.testing.assert_close(child.owner.master, reference, rtol=1e-6, atol=2e-7)
                assert not torch.equal(child.owner.master[3], untouched_before)
                for field in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(
                        child.optimizer.state[child.owner.master][field], optimizer.state[reference][field],
                        rtol=2e-6, atol=1e-8,
                    )

        with patch.object(native, "clip_grad_by_total_norm_fp32", host_clip):
            matched_step(0.4, first_batches)
            matched_step(1.0, empty_batch)
            chain = native.ChainedOptimizer(children)
            chain.zero_grad()
            if rank == 1:
                children[0].owner.accumulate_row_gradients(
                    torch.tensor([0]), torch.tensor([[torch.inf, 0.0, 0.0]], dtype=torch.bfloat16),
                )
            assert chain.step() == (False, None, None)
            assert all(child.param_groups[0]["step"] == 2 for child in children)
            chain.zero_grad()
            assert not torch.count_nonzero(children[0].owner.gradient)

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
            matched_step(-0.3, resumed_batches)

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
