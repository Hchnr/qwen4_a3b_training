"""Exercise the dense residency schedule using native FSDP2 on two CPU ranks."""

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _compare_updates(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from torch import nn
    from torch.distributed.device_mesh import DeviceMesh

    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.decoder = nn.Module()
            self.vision_model.decoder.layers = nn.Sequential(nn.Linear(4, 4))
            self.language_model = nn.Module()
            decoder = self.language_model.decoder = nn.Module()
            decoder.layers = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
            self._fsdp_modules = {nn.Linear}

        def forward(self, x):
            return self.language_model.decoder.layers(self.vision_model.decoder.layers(x))

    def run(language_layers, vision_layers, dtype):
        torch.manual_seed(1)
        model = Model().to(dtype)
        config = SimpleNamespace(transformer_impl="transformer_engine", recompute_granularity=None)
        ddp = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
        setup = _torch_fsdp2_dense_schedule(
            forward_prefetch=False, accumulate_layers=language_layers, accumulate_vision=vision_layers,
        ) if language_layers or vision_layers else nullcontext()
        with setup, patch.object(native.DeviceMesh, "from_group", return_value=cpu_mesh):
            model = native.TorchFullyShardedDataParallel(config, ddp, model, process_group=dist.group.WORLD)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        results = []
        with (
            patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
            patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as scatter,
        ):
            for step in range(2):
                optimizer.zero_grad()
                for microbatch in range(3):
                    x = torch.arange(8, dtype=torch.float32).reshape(2, 4) * 0.1 + rank + step + 0.2 * microbatch
                    model(x.to(dtype)).float().square().sum().backward()
                # Access to local shards here also checks the final backward resharded before the optimizer.
                results.extend(p.grad.to_local().clone() for p in model.parameters())
                optimizer.step()
                results.extend(p.detach().to_local().clone() for p in model.parameters())
        return results, (gather.call_count, scatter.call_count)

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        cpu_mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        with patch("megatron.core.num_microbatches_calculator.get_num_microbatches", return_value=3):
            for dtype in (torch.float32, torch.bfloat16):
                reference, baseline_calls = run(0, False, dtype)
                assert baseline_calls == (36, 18)
                for language, vision, calls in ((1, False, (26, 14)), (0, True, (26, 14)), (1, True, (16, 10))):
                    actual, resident_calls = run(language, vision, dtype)
                    for ref, val in zip(reference, actual, strict=True):
                        tolerances = {"rtol": 0.02, "atol": 0.03} if dtype is torch.bfloat16 else {}
                        torch.testing.assert_close(ref, val, **tolerances)
                    assert resident_calls == calls
    finally:
        dist.destroy_process_group()


def test_dense_residency_avoids_collectives_and_preserves_optimizer_updates(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core.distributed.torch_fully_sharded_data_parallel")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Native CPU FSDP2 requires Gloo")
    torch.multiprocessing.spawn(_compare_updates, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
