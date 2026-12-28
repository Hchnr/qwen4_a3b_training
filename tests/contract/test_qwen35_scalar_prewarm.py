from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _check_prewarm(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    from qwen_sft.megatron.callbacks import _prewarm_fsdp2_scalar_collectives

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        pp = [dist.new_group([r]) for r in range(2)][rank]
        shard_group = dist.new_group([0, 1])
        mesh = DeviceMesh.from_group(shard_group, "cpu")
        model = torch.nn.Linear(2, 2, bias=False)
        # Exercise the explicit native token group, not the fallback dp_cp group.
        model.pg_collection = SimpleNamespace(pp=pp, dp_cp=pp, dp_cp_gtp_remat=dist.group.WORLD)
        model.weight.grad = torch.full_like(model.weight, 3)
        saved = model.weight.detach().clone()
        opt = SimpleNamespace(get_grad_stats_parallel_group=lambda: pp)
        optimizer = SimpleNamespace(chained_optimizers=[opt, opt])
        with (
            patch.object(dist, "broadcast", wraps=dist.broadcast) as broadcast,
            patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
        ):
            _prewarm_fsdp2_scalar_collectives(model, optimizer, mesh)
        (call,) = broadcast.call_args_list
        assert call.kwargs == {"src": rank, "group": pp}
        assert call.args[0].dtype == torch.int32 and call.args[0].ndim == 0
        observed = [(c.kwargs["group"], c.args[0].dtype, c.args[0].ndim, c.kwargs.get("op", dist.ReduceOp.SUM))
                    for c in reduce.call_args_list]
        assert observed == [
            (dist.group.WORLD, torch.int32, 0, dist.ReduceOp.SUM),
            (shard_group, torch.float32, 1, dist.ReduceOp.SUM),
            (pp, torch.float32, 1, dist.ReduceOp.SUM),
            (pp, torch.int32, 1, dist.ReduceOp.MAX),
        ]
        torch.testing.assert_close(model.weight, saved, atol=0, rtol=0)
        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 3), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_fsdp2_scalar_prewarm_including_singletons(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.training.callbacks")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Two CPU ranks require Gloo")
    torch.multiprocessing.spawn(_check_prewarm, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
