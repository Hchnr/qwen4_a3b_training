"""Round-trip distinct EP and Engram owners alongside a replicated dense mesh."""

from datetime import timedelta
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _mixed_mesh_roundtrip(rank, directory, world, dense_shards):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard

    from qwen_sft.megatron import fsdp2_moe_checkpoint as mixed

    dist.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank,
                            world_size=world, timeout=timedelta(seconds=60))
    try:
        torch.set_num_threads(1)
        world_mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        dense_mesh = init_device_mesh("cpu", (world // dense_shards, dense_shards),
                                      mesh_dim_names=("replicate", "shard"))
        # EP stays node-local even when one dense shard group spans two nodes.
        ep = 2
        expert_mesh = init_device_mesh("cpu", (world // ep, ep), mesh_dim_names=("edp", "ep"))
        expert_dp_mesh = expert_mesh["edp"]
        assert dist.get_process_group_ranks(expert_dp_mesh.get_group()) == list(range(rank % ep, world, ep))
        assert dist.get_process_group_ranks(dense_mesh["replicate"].get_group()) == list(
            range(rank % dense_shards, world, dense_shards)
        )
        groups = [dist.new_group([i]) for i in range(world)]
        owner_mesh = DeviceMesh.from_group(groups[rank], "cpu")
        parallel_state = SimpleNamespace(
            get_expert_model_parallel_rank=expert_mesh["ep"].get_local_rank,
            get_expert_model_parallel_world_size=lambda: ep,
            get_expert_data_parallel_group=expert_dp_mesh.get_group,
        )

        class OptimizerPart:
            is_stub_optimizer = False

            def __init__(self, entries, reset):
                self.entries = entries
                self.group = {"params": list(entries)}
                if not reset:
                    self.group["step"] = 49  # One skipped update in 50 iterations.

            def state_dict(self, is_loading=False):
                assert is_loading
                return {
                    "optimizer": {"state": self.entries, "param_groups": [self.group.copy()]},
                    "fp32_from_fp16_params": [[entry["exp_avg"] * 3 for entry in self.entries.values()]],
                }

        class Chained:
            def __init__(self, *parts):
                self.chained_optimizers = parts

            def state_dict(self):
                raise AssertionError("The native wrapper does not build torch DCP load templates")

        def shard(number, mesh, placements):
            return DTensor.from_local(torch.full((2, 3), number, dtype=torch.float32), mesh, placements)

        def payload(reset=False):
            dense = shard(0 if reset else rank % dense_shards + 1, dense_mesh, (Replicate(), Shard(0)))
            expert = shard(0 if reset else rank + 11, expert_dp_mesh, (Shard(0),))
            engram = shard(0 if reset else rank + 21, world_mesh, (Shard(0),))
            engram_owner = shard(0 if reset else rank + 31, owner_mesh, (Shard(0),))
            optimizer = Chained(
                OptimizerPart({0: {"exp_avg": dense * 2}, 1: {"exp_avg": engram_owner}}, reset),
                OptimizerPart({0: {"exp_avg": expert * 2}}, reset),
            )
            return {
                "iteration": 0 if reset else 50,
                "checkpoint_version": 3.1,
                "rng_state": [{"torch_rng_state": torch.tensor([0 if reset else i + 5])} for i in range(world)],
                "model": {"dense.weight": dense, "expert.weight0": expert, "engram.weight": engram},
                "optimizer": optimizer.state_dict(is_loading=reset),
            }

        checkpoint = directory / "ckpt"
        native = SimpleNamespace(ChainedOptimizer=Chained, Float16OptimizerWithFloat16Params=OptimizerPart)
        with (
            patch.dict(sys.modules, {"megatron.core": SimpleNamespace(parallel_state=parallel_state),
                                     "megatron.core.optimizer.optimizer": native}),
            mixed.qwen4_fsdp2_checkpoint(),
        ):
            original = payload()
            dcp.save(original, checkpoint_id=checkpoint)
            restored = payload(reset=True)
            dcp.load_state_dict(restored, dcp.FileSystemReader(checkpoint))

        keys = dcp.FileSystemReader(checkpoint).read_metadata().state_dict_metadata
        for i in range(ep):
            assert len(keys[f"model.expert.weight0.expert_{i}"].chunks) == world // ep
            assert f"optimizer.1.optimizer.state.0.exp_avg.expert_{i}" in keys
            assert f"optimizer.1.fp32_from_fp16_params.0.0.expert_{i}" in keys
        for i in range(world):
            assert f"optimizer.0.optimizer.state.1.exp_avg.owner_{i}" in keys
        assert len(keys["model.dense.weight"].chunks) == dense_shards
        assert len(keys["optimizer.0.optimizer.state.0.exp_avg"].chunks) == dense_shards
        assert len(keys["model.engram.weight"].chunks) == world

        assert restored["iteration"] == 50
        assert restored["rng_state"][rank]["torch_rng_state"].item() == rank + 5
        for name in original["model"]:
            torch.testing.assert_close(restored["model"][name].to_local(), original["model"][name].to_local())
        for actual, expected in zip(restored["optimizer"], original["optimizer"], strict=True):
            assert actual["optimizer"]["param_groups"][0]["step"] == 49
            for a, b in zip(actual["fp32_from_fp16_params"][0], expected["fp32_from_fp16_params"][0], strict=True):
                torch.testing.assert_close(a.to_local(), b.to_local())
            for name in expected["optimizer"]["state"]:
                a = actual["optimizer"]["state"][name]["exp_avg"]
                b = expected["optimizer"]["state"][name]["exp_avg"]
                torch.testing.assert_close(a.to_local(), b.to_local())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("world", "dense_shards"), [(4, 2), (8, 4)], ids=["node-local", "cross-node"])
def test_qwen4_mixed_mesh_checkpoint_roundtrip(tmp_path, world, dense_shards):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Mixed-mesh DCP test requires CPU Gloo")
    torch.multiprocessing.start_processes(
        _mixed_mesh_roundtrip, args=(tmp_path, world, dense_shards), nprocs=world, start_method="fork",
    )


def test_native_chained_optimizer_materializes_checkpoint_template():
    torch = pytest.importorskip("torch")
    native = pytest.importorskip("megatron.core.optimizer.optimizer")

    from qwen_sft.megatron.fsdp2_moe_checkpoint import qwen4_fsdp2_checkpoint

    def part():
        # Exercise the native checkpoint method without the wrapper's CUDA
        # overflow buffer or a distributed optimizer update.
        wrapper = object.__new__(native.Float16OptimizerWithFloat16Params)
        wrapper.is_stub_optimizer = False
        wrapper.grad_scaler = None
        wrapper.config = None
        wrapper.fp32_from_float16_groups = []
        param = torch.nn.Parameter(torch.ones(3))
        wrapper.optimizer = torch.optim.AdamW([param])
        wrapper.init_state_fn = lambda adam, _: adam.state[param].setdefault("exp_avg", torch.zeros_like(param))
        return wrapper

    chained = native.ChainedOptimizer([part(), part()])
    with qwen4_fsdp2_checkpoint():
        saved = chained.state_dict()
        loading = chained.state_dict(is_loading=True)
    assert len(loading) == len(saved) == 2
    for state in loading:
        torch.testing.assert_close(state["optimizer"]["state"][0]["exp_avg"], torch.zeros(3))
