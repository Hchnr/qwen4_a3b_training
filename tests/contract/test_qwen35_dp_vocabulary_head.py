"""Compare the DP vocabulary head to the full-row Action58 head under native FSDP2."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from test_qwen35_masked_head_fsdp_schedule import _Model


def _compare(rank, world, rendezvous, backend):
    import torch.distributed as dist
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from torch.distributed.device_mesh import DeviceMesh

    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule, _torch_fsdp2_token_normalization
    from qwen_sft.megatron.linear_ce import enable_dp_vocabulary_head, enable_masked_head

    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=rendezvous, world_size=world, rank=rank,
                            timeout=timedelta(seconds=90))
    mesh = DeviceMesh.from_group(dist.group.WORLD, device.type)
    rows, chunk_rows = 65, 32
    width, vocab = (64, 248_320) if backend == "nccl" else (8, 48)

    def run(dtype, sharded):
        torch.manual_seed(684)
        model = _Model()
        model.language_model.decoder.layers = nn.Sequential(nn.Linear(width, width), nn.Linear(width, width))
        model.language_model.output_layer = nn.Linear(width, vocab, bias=False)
        model.to(device=device, dtype=dtype)
        if sharded:
            enable_dp_vocabulary_head([model], chunk_rows=chunk_rows, expected_rows=rows)
        else:
            enable_masked_head([model], chunk_rows=chunk_rows)
        config = SimpleNamespace(transformer_impl="transformer_engine", recompute_granularity="full")
        ddp_config = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
        with (_torch_fsdp2_dense_schedule(forward_prefetch=False, accumulate_layers=0, accumulate_vision=False,
                                          skip_masked_head_backward_unshard=not sharded, dp_vocabulary_head=sharded),
              patch.object(native.DeviceMesh, "from_group", return_value=mesh)):
            wrapper = native.TorchFullyShardedDataParallel(config, ddp_config, model, process_group=dist.group.WORLD)

        head = model.language_model.output_layer
        shard = head.weight
        fqn = tuple(wrapper.state_dict())
        optimizer = torch.optim.SGD(wrapper.parameters(), lr=0.125, foreach=False)
        observations = []

        def head_calls():
            count = width * vocab
            return (
                sum(call.args[0].numel() == count for call in gather.call_args_list),
                sum((call.kwargs["input"] if "input" in call.kwargs else call.args[1]).numel() == count
                    for call in scatter.call_args_list),
            )

        with (patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
              patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as scatter,
              _torch_fsdp2_token_normalization()):
            for step in range(2):
                optimizer.zero_grad()
                count = torch.zeros((), device=device, dtype=torch.int64)
                with torch.no_grad():
                    model.tail.gain.fill_(1.0 if step == 0 else 0.5)
                for mb in range(3):
                    g = torch.Generator().manual_seed(71 + 100 * step + 10 * rank + mb)
                    x = torch.randn(rows, 1, width, generator=g).to(device, dtype).requires_grad_()
                    labels = torch.randint(0, vocab, (1, rows), generator=g).to(device)
                    labels[0, :3] = torch.tensor([-100, 0, vocab - 1], device=device)
                    mask = (torch.rand(1, rows, generator=g) > (0.1 + 0.6 * rank / world)).to(device).float()
                    if mb == 1 and rank == 0:
                        mask.zero_()
                    mask[0, 0] = 0
                    losses, scalar = wrapper(x, labels=labels, mask=mask)
                    assert losses.dtype == torch.float32 and not losses.requires_grad
                    assert losses[0, 0].item() == 0
                    observations.extend((losses.detach(), scalar.detach()))
                    # An arbitrary downstream scalar can differ across ranks.
                    (scalar * (1.0 + rank / world)).backward()
                    observations.append(x.grad.detach())
                    count.add_(mask.sum().long())
                    assert head.weight is shard
                dist.all_reduce(count)
                wrapper.scale_gradients(1.0 / count)
                observations.extend(p.grad.to_local().clone() for p in wrapper.parameters())
                optimizer.step()
                observations.extend(p.to_local().detach().clone() for p in wrapper.parameters())

            transfers = head_calls()
            gather.reset_mock()
            scatter.reset_mock()
            with torch.no_grad():
                unlabeled = wrapper(x)
                labeled, scalar = wrapper(x, labels=labels, mask=mask)
            assert unlabeled.shape == (rows, 1, vocab) and head.weight is shard
            assert head_calls() == ((1 if sharded else 2), 0), head_calls()
            observations.extend((unlabeled.clone(), labeled.clone(), scalar.clone()))
            gather.reset_mock()
            scatter.reset_mock()
            optimizer.zero_grad()
            logits = wrapper(x)
            logits.float().square().mean().backward()
            assert head_calls() == (2, 1), head_calls()
            observations.extend(p.grad.to_local().clone() for p in wrapper.parameters())
        return observations, transfers, fqn

    try:
        for dtype in ((torch.float32, torch.bfloat16) if backend == "gloo" else (torch.bfloat16,)):
            expected, baseline_transfers, expected_fqn = run(dtype, False)
            observed, transfers, fqn = run(dtype, True)
            assert baseline_transfers == (6, 6) and transfers == (0, 0), (baseline_transfers, transfers)
            assert fqn == expected_fqn
            tolerances = {"atol": 0.003, "rtol": 0.018} if dtype == torch.bfloat16 else {"atol": 3e-6, "rtol": 1e-5}
            for got, ref in zip(observed, expected, strict=True):
                torch.testing.assert_close(got, ref, **tolerances)
    finally:
        dist.destroy_process_group()


def test_dp_vocabulary_head_gloo(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("DP vocabulary head CPU contract requires Gloo")
    torch.multiprocessing.spawn(_compare, args=(2, (tmp_path / "gloo").as_uri(), "gloo"), nprocs=2)


def test_dp_vocabulary_head_nccl8(tmp_path):
    if torch.cuda.device_count() < 8 or not torch.distributed.is_nccl_available():
        pytest.skip("DP8 vocabulary head CUDA contract requires eight GPUs and NCCL")
    torch.multiprocessing.spawn(_compare, args=(8, (tmp_path / "nccl").as_uri(), "nccl"), nprocs=8)
