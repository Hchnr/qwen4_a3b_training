"""Run pinned FSDP2 on two CPU ranks and observe resident weights inside head backward."""

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _compare(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from torch import nn
    from torch.distributed.device_mesh import DeviceMesh

    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule

    snapshots = []

    class Inspect(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, head, previous):
            ctx.head, ctx.previous = head, previous
            return value

        @staticmethod
        def backward(ctx, grad):
            head, = ctx.head._get_fsdp_state()._fsdp_param_groups
            previous, = ctx.previous._get_fsdp_state()._fsdp_param_groups
            snapshots.append((head.is_unsharded, previous._all_gather_result is not None or previous.is_unsharded))
            return grad, None, None

    class Head(nn.Linear):
        def forward(self, x, previous):
            # As in training, the output FSDP state has already run its pre-backward
            # hook when autograd enters the head's own operation.
            return Inspect.apply(super().forward(x), self, previous)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.decoder = nn.Module()
            self.language_model.decoder.layers = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
            self.language_model.output_layer = Head(4, 8, bias=False)
            self._fsdp_modules = {nn.Linear}

        def forward(self, x):
            layers = self.language_model.decoder.layers
            return self.language_model.output_layer(layers(x), layers[-1])

    def run(mode):
        torch.manual_seed(42)
        model = Model().bfloat16()
        config = SimpleNamespace(transformer_impl="transformer_engine", recompute_granularity="full")
        ddp = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
        schedule = _torch_fsdp2_dense_schedule(
            forward_prefetch=False, accumulate_layers=0, accumulate_vision=False, defer_output_prefetch=True,
        ) if mode == "self" else nullcontext()
        with schedule, patch.object(native.DeviceMesh, "from_group", return_value=mesh):
            wrapper = native.TorchFullyShardedDataParallel(config, ddp, model, process_group=dist.group.WORLD)
        head = model.language_model.output_layer
        if mode == "empty":
            head.set_modules_to_backward_prefetch([])
        optimizer = torch.optim.SGD(wrapper.parameters(), lr=.02)
        observations = []
        snapshots.clear()
        with (patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
              patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as scatter):
            for step in range(2):
                optimizer.zero_grad()
                for mb in range(2):
                    x = (torch.arange(8).reshape(2, 4).float() / 8 + rank + step + mb / 3).bfloat16()
                    x.requires_grad_()
                    y = wrapper(x)
                    y.float().square().sum().backward()
                    observations.extend((y.detach().clone(), x.grad.clone()))
                observations.extend(p.grad.to_local().clone() for p in wrapper.parameters())
                optimizer.step()
                observations.extend(p.to_local().detach().clone() for p in wrapper.parameters())
            return observations, list(snapshots), (gather.call_count, scatter.call_count)

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        refs, snapshots_ref, counts = run("native")
        assert counts == (24, 12) and snapshots_ref == [(True, True)] * 4
        for mode in ("empty", "self"):
            actual, records, collectives = run(mode)
            assert records == [(True, mode == "empty")] * 4
            assert collectives == counts
            for got, ref in zip(actual, refs, strict=True):
                torch.testing.assert_close(got, ref, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_defer_one_head_backward_prefetch(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core.distributed.torch_fully_sharded_data_parallel")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Native CPU FSDP2 requires Gloo")
    torch.multiprocessing.spawn(_compare, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
