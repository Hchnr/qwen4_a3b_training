"""Native dense HSDP wrapping, global token weighting and restart on CPU/Gloo."""

from datetime import timedelta
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def test_dense_hsdp_rejects_a_shard_cutting_through_a_node():
    pytest.importorskip("torch")
    from qwen_sft.megatron.fsdp import _dense_hsdp_mesh_shape

    placements = [(f"node-{rank // 8}", str(rank % 8), "8") for rank in range(64)]
    assert _dense_hsdp_mesh_shape(placements, 16) == (4, 16)
    with pytest.raises(ValueError, match="node sizes dividing"):
        _dense_hsdp_mesh_shape(placements, 4)
    placements[7], placements[8] = placements[8], placements[7]
    with pytest.raises(ValueError, match="contiguous nodes"):
        _dense_hsdp_mesh_shape(placements, 16)


def _check_dense_hsdp(rank, path):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from megatron.core.optimizer import optimizer as native_optimizer
    from torch import nn
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    from torch.distributed.tensor import Replicate, Shard

    from qwen_sft.megatron import fsdp

    # Simulate two two-rank nodes on the same host. The collectives and mesh
    # are real; only the launcher placement metadata is supplied by the test.
    dist.init_process_group("gloo", init_method=(path / "init").as_uri(),
                            rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        torch.set_num_threads(1)

        def make_model():
            torch.manual_seed(71)
            model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 2)).double()
            model._fsdp_modules = {nn.Linear}
            return model

        def make_sharded():
            model = make_model()
            model_config = SimpleNamespace(transformer_impl="transformer_engine", recompute_granularity=None)
            ddp_config = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
            host = SimpleNamespace(gethostname=lambda: f"node-{rank // 2}")
            with (patch.object(fsdp, "socket", host),
                  patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": str(rank % 2)})):
                wrapper = native.TorchFullyShardedDataParallel(
                    model_config, ddp_config, model, process_group=dist.group.WORLD,
                )
            assert tuple(wrapper.device_mesh.shape) == (2, 2)
            assert all(p.placements == (Replicate(), Shard(0)) for p in wrapper.parameters())
            return wrapper, torch.optim.AdamW(wrapper.parameters(), lr=0.01, foreach=False)

        def data(owner, microbatch, update):
            rows = 1 + (owner + microbatch) % 3
            return torch.arange(4 * rows, dtype=torch.float64).reshape(rows, 4) / 18 + owner + update / 10

        def train_one(sharded, optim, update, serial, reference_optimizer):
            reference_optimizer.zero_grad()
            optim.zero_grad()
            reference = [data(owner, microbatch, update) for owner in range(4) for microbatch in range(2)]
            all_rows = sum(len(x) for x in reference)
            loss = sum(serial(x).square().sum() for x in reference) / all_rows
            loss.backward()
            local_rows = 0
            for microbatch in range(2):
                x = data(rank, microbatch, update)
                local_rows += len(x)
                sharded(x).square().sum().backward()
            count = torch.tensor(local_rows, dtype=torch.float64)
            dist.all_reduce(count)
            assert count.item() == all_rows
            sharded.scale_gradients(count.reciprocal())
            for expected, actual in zip(serial.parameters(), sharded.parameters(), strict=True):
                torch.testing.assert_close(actual.grad.full_tensor(), expected.grad)
            norm = native_optimizer.get_grad_norm_fp32([p.grad for p in sharded.parameters()])
            expected_norm = torch.nn.utils.clip_grad_norm_(serial.parameters(), 0.3)
            torch.testing.assert_close(norm, expected_norm)
            torch._foreach_mul_([p.grad.to_local() for p in sharded.parameters()],
                                min(1, 0.3 / (norm.item() + 1e-6)))
            reference_optimizer.step()
            optim.step()
            for expected, actual in zip(serial.parameters(), sharded.parameters(), strict=True):
                torch.testing.assert_close(actual.full_tensor(), expected)

        # The pinned norm kernel hard-codes CUDA. The production adapter still
        # selects the unique shards and passes the reduction group to this CPU kernel.
        def cpu_norm(grads, norm_type, grad_stats_parallel_group):
            assert norm_type == 2 and grad_stats_parallel_group == dist.group.WORLD
            squared = sum((grad.square().sum() for grad in grads), torch.zeros((), dtype=torch.float64))
            dist.all_reduce(squared, group=grad_stats_parallel_group)
            return squared.sqrt()

        with (patch.object(native_optimizer, "get_grad_norm_fp32", cpu_norm),
              patch("megatron.core.num_microbatches_calculator.get_num_microbatches", return_value=2),
              fsdp._torch_fsdp2_dense_hsdp(2, device_type="cpu"),
              fsdp._torch_fsdp2_token_normalization(), fsdp._torch_fsdp2_global_shard_norm()):
            serial = make_model()
            reference_optimizer = torch.optim.AdamW(serial.parameters(), lr=0.01, foreach=False)
            sharded, optim = make_sharded()
            train_one(sharded, optim, 0, serial, reference_optimizer)
            params, moments = get_state_dict(sharded.module, optim)
            dcp.save({"model": params, "optimizer": moments}, checkpoint_id=path / "checkpoint")
            resumed, resumed_optim = make_sharded()
            params, moments = get_state_dict(resumed.module, resumed_optim)
            payload = {"model": params, "optimizer": moments}
            dcp.load(payload, checkpoint_id=path / "checkpoint")
            set_state_dict(resumed.module, resumed_optim, model_state_dict=params, optim_state_dict=moments)
            train_one(resumed, resumed_optim, 1, serial, reference_optimizer)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1", reason="requires pinned Megatron")
def test_dense_hsdp_native_update_and_dcp(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core.distributed.torch_fully_sharded_data_parallel")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Native CPU FSDP2 requires Gloo")
    torch.multiprocessing.spawn(_check_dense_hsdp, args=(tmp_path,), nprocs=4)
