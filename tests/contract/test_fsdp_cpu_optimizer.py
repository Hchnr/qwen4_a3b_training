"""Check CPU FP32 AdamW state for native BF16 optimizer shards."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_cpu_shard_adamw_matches_uninterrupted_fp32_cpu_adamw(tmp_path):
    pytest.importorskip("torch")
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()), str(tmp_path),
    ], env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}, check=True, timeout=90)


def _run_distributed(checkpoint):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.tensor import DTensor, DeviceMesh, Shard

    from qwen4_train.megatron.fsdp_optimizer import CPUShardAdamW

    # Native FSDP 2 sharded parameters accept a gradient dtype independent of
    # the optimizer-facing weight dtype. Mirror that storage contract on CPU.
    class Parameter(torch.nn.Parameter):
        @property
        def grad(self):
            return getattr(self, "_fsdp_grad", None)

        @grad.setter
        def grad(self, value):
            self._fsdp_grad = value

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        owner = str(rank)
        options = dict(lr=0.01, weight_decay=0.1, betas=(0.9, 0.999), eps=1e-8)
        initial = (torch.arange(12).reshape(4, 3) / 10 - 0.5 + rank).bfloat16()
        parameter = Parameter(initial.clone())
        reference = torch.nn.Parameter(initial.float())
        optimizer = CPUShardAdamW([parameter], **options)
        reference_optimizer = torch.optim.AdamW([reference], fused=True, **options)

        def step(parameter, optimizer, multiplier):
            gradient = torch.arange(1, 13).reshape(4, 3).float().mul_(multiplier * (rank + 1))
            parameter.grad = gradient
            reference.grad = gradient.clone()
            optimizer.step()
            reference_optimizer.step()
            assert torch.equal(parameter, reference.bfloat16())
            actual = optimizer.state[parameter]
            assert torch.equal(actual["master_param"], reference)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(actual[key], reference_optimizer.state[reference][key])

        for multiplier in (0.01, -0.02):
            step(parameter, optimizer, multiplier)
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu", mesh_dim_names=("ep",))
        model = DTensor.from_local(parameter.detach(), mesh, (Shard(0),), run_check=False)
        dcp.save({"model": model, "optimizer": {"state": {}, "qwen4_cpu_adamw_owners": {
            owner: optimizer.local_checkpoint_state({parameter: "embedding.weight"}, loading=False),
        }}}, checkpoint_id=checkpoint)

        restored = Parameter(torch.zeros_like(initial))
        resumed = CPUShardAdamW([restored], **options)
        restored_weight = DTensor.from_local(restored.detach(), mesh, (Shard(0),), run_check=False)
        states = resumed.local_checkpoint_state({restored: "embedding.weight"}, loading=True)
        dcp.load({"model": restored_weight, "optimizer": {"state": {}, "qwen4_cpu_adamw_owners": {
            owner: states,
        }}}, checkpoint_id=checkpoint)
        resumed.load_local_checkpoint_state(states, {restored: "embedding.weight"})
        assert torch.equal(restored, parameter)
        step(restored, resumed, 0.03)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed(Path(sys.argv[1]))
