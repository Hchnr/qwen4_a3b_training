"""Two-GPU regression for retained expert storage and precision-aware Adam."""
import socket

import pytest
import torch


def _worker(rank, port):
    import sys

    sys.modules["modelopt"] = None
    from torch import nn
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from transformer_engine.pytorch.optimizers import FusedAdam
    from qwen_sft.megatron.expert_storage import (
        share_expert_storage,
        validate_expert_storage_aliases,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    mesh = init_device_mesh("cuda", (2,))

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.packed_weight = nn.Parameter(
                torch.randn(32, 16, 16, device="cuda", dtype=torch.bfloat16) * .02
            )
            self.packed_weight.grad_dtype = torch.float32

        def forward(self, x):
            return torch.einsum("gmi,gni->gmn", x, self.packed_weight)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.expert = Expert()

        def forward(self, x):
            return self.expert(x)

    results = {}
    try:
        for alias in (False, True):
            torch.manual_seed(151)
            model = Model()
            fully_shard(model.expert, mesh=mesh, reshard_after_forward=False)
            fully_shard(model, mesh=mesh)
            if alias:
                records, removed = share_expert_storage([model.expert])
                assert removed == 8192
            # Match the production optimizer's local references, after alias setup.
            params = list(model.parameters())
            local_params = [nn.Parameter(p.to_local().detach()) for p in params]
            optimizer = FusedAdam(
                local_params, lr=.001, weight_decay=.01, master_weights=True,
                store_param_remainders=True, master_weight_dtype=torch.float32,
                use_decoupled_grad=True, exp_avg_dtype=torch.bfloat16,
                exp_avg_sq_dtype=torch.bfloat16,
            )
            snapshots = []
            for step in range(4):
                for micro in range(3):
                    torch.manual_seed(900 + rank * 100 + step * 3 + micro)
                    x = torch.randn(32, 33, 16, device="cuda", dtype=torch.bfloat16)
                    dy = torch.randn_like(x) * .01
                    final = micro == 2
                    model.expert.set_requires_gradient_sync(final)
                    model.expert.set_reshard_after_backward(final)
                    output = model(x)
                    output.backward(dy)
                torch.cuda.synchronize()
                grads = [p.grad.to_local().clone() for p in params]
                assert all(g.dtype == torch.float32 for g in grads)
                snapshots.append([output.detach().cpu(), *[g.cpu() for g in grads]])
                with torch.no_grad():
                    for p, local, grad in zip(params, local_params, grads, strict=True):
                        assert p.to_local().data_ptr() == local.data_ptr()
                        p.grad = None
                        local.decoupled_grad = grad
                    optimizer.step()
                    for local in local_params:
                        local.decoupled_grad = None
                snapshots[-1].extend(p.to_local().detach().cpu().clone() for p in params)
                if alias:
                    validate_expert_storage_aliases(records)
            for local in local_params:
                for _, value in sorted(optimizer.state[local].items()):
                    if isinstance(value, torch.Tensor):
                        snapshots[-1].append(value.detach().cpu().clone())
            results[alias] = snapshots
            del model, params, local_params, optimizer, grads, output, x, dy
            torch.cuda.empty_cache()
        for baseline, shared in zip(results[False], results[True], strict=True):
            for expected, actual in zip(baseline, shared, strict=True):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_shared_storage_preserves_accumulated_gradients_and_adam_state():
    from torch.distributed.fsdp import FSDPModule

    if torch.cuda.device_count() < 2 or not hasattr(FSDPModule, "set_keep_unsharded_storage"):
        pytest.skip("requires two GPUs and FSDP2 keep-unsharded-storage support")
    pytest.importorskip("transformer_engine.pytorch.optimizers")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(port,), nprocs=2, join=True)
