"""Pinned CPU FSDP checks for the copy-engine integration and in-place NCCL contract."""

from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.config import load_run_settings
from qwen_sft.megatron import copy_engine as ce


def test_single_recipe_switch_and_launch_guards(monkeypatch):
    configs = Path(__file__).resolve().parents[2] / "configs/run"
    base = "qwen35_bf16_16128_g32_balance_fixed_slots3"
    original = load_run_settings(configs / f"{base}.toml")
    selected = load_run_settings(configs / f"{base}_copy_engine.toml")
    assert replace(selected, train=replace(selected.train, torch_fsdp2_copy_engine_all_gather=False)) == original
    assert "torch_fsdp2_copy_engine_all_gather" not in original.snapshot_dict()["train"]
    assert selected.snapshot_dict()["train"]["torch_fsdp2_copy_engine_all_gather"] is True
    assert (selected.sft.sequence_length, selected.gradient_accumulation(8)) == (16128, 4)
    for changes in ({"tp": 2}, {"cp": 2}, {"torch_fsdp2": False}):
        with pytest.raises(ValueError):
            replace(selected, parallel=replace(selected.parallel, **changes)).validate()
    monkeypatch.delenv("NCCL_CTA_POLICY", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("WORLD_SIZE", "16")
    with pytest.raises(ValueError, match="one torchrun node"):
        ce.configure_copy_engine_process()
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("NCCL_CTA_POLICY", "1")
    with pytest.raises(ValueError, match="CTA_POLICY"):
        ce.configure_copy_engine_process()
    monkeypatch.delenv("NCCL_CTA_POLICY")
    with patch.object(ce.symm_mem, "get_mem_pool", None), pytest.raises(RuntimeError, match="MemPool"):
        ce.configure_copy_engine_process()
    ce.configure_copy_engine_process()
    assert ce.os.environ["NCCL_CTA_POLICY"] == "2"


def test_one_eager_communicator_and_pool_for_language_decoder_only(monkeypatch):
    group = Mock(group_name="fsdp")
    group.size.return_value = 8
    group.rank.return_value = 3
    group._get_backend.return_value = SimpleNamespace()
    device = torch.device("cuda", 3)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("NCCL_CTA_POLICY", "2")
    owner = Mock()
    owner._get_fsdp_state.return_value._fsdp_param_groups = [SimpleNamespace(mesh_info=SimpleNamespace(shard_process_group=group))]
    second = Mock()
    second._get_fsdp_state.return_value = owner._get_fsdp_state.return_value
    model = Mock()
    model.language_model.decoder.layers = [owner, second]
    native_units = (model, model.language_model.output_layer, model.vision_model.decoder, model.language_model.embedding)
    model.modules.return_value = (owner, second, *native_units)
    with (patch.object(ce, "FSDPModule", Mock), patch.object(dist, "get_world_size", return_value=8),
          patch.object(dist, "ProcessGroupNCCL", SimpleNamespace), patch.object(torch.cuda, "current_device", return_value=3),
          patch.object(dist, "barrier") as barrier, patch.object(ce.symm_mem, "set_backend") as set_backend,
          patch.object(ce.symm_mem, "get_mem_pool") as get_pool):
        ce.install_copy_engine_all_gather(model, group)
    set_backend.assert_called_once_with("NCCL")
    barrier.assert_called_once_with(group=group, device_ids=[3])
    get_pool.assert_called_once_with(device)
    comm, = owner.set_custom_all_gather.call_args.args
    second.set_custom_all_gather.assert_called_once_with(comm)
    for unit in native_units:
        unit.set_custom_all_gather.assert_not_called()
    owner.set_custom_reduce_scatter.assert_not_called()
    with (patch.object(torch.cuda, "use_mem_pool", return_value=nullcontext()) as pool_context,
          patch.object(torch, "empty", return_value=object()) as alloc):
        comm.allocate((512,), dtype=torch.bfloat16, device=device)
    pool_context.assert_called_once_with(get_pool.return_value, device=device)
    alloc.assert_called_once_with((512,), dtype=torch.bfloat16, device=device)


def test_only_rendezvous_full_output_and_reject_non_rank_slice():
    comm = object.__new__(ce.CopyEngineAllGather)
    group = SimpleNamespace(size=lambda: 8, group_name="fsdp")
    comm.rank, comm.group, comm.device = 3, group, torch.device("cpu")
    out = torch.zeros(8 * 17, dtype=torch.bfloat16)
    shard = out.narrow(0, 3 * 17, 17)
    with patch.object(ce.symm_mem, "rendezvous") as register, patch.object(dist, "all_gather_into_tensor") as gather:
        result = comm(out, shard, group, async_op=True)
        assert result is gather.return_value
        register.assert_called_once_with(out, group="fsdp")
        gather.assert_called_once_with(out, shard, group=group, async_op=True)
        for invalid in (out[:17], shard.clone(), out[::8], shard[:16], shard.view(torch.int16)):
            with pytest.raises(RuntimeError, match="in-place input slice"):
                comm(out, invalid, group)
        assert gather.call_count == register.call_count == 1


def _gloo_compare(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        group = dist.group.WORLD
        mesh = DeviceMesh.from_group(group, "cpu")

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.root_bias = nn.Parameter(torch.randn(8))
                self.vision_model = nn.Linear(12, 12)
                self.language_model = nn.Module()
                self.language_model.decoder = nn.Module()
                self.language_model.decoder.layers = nn.ModuleList((nn.Linear(12, 16), nn.Linear(16, 8)))
                self.language_model.output_layer = nn.Linear(8, 8)

            def forward(self, x):
                x = self.vision_model(x)
                for layer in self.language_model.decoder.layers:
                    x = torch.nn.functional.silu(layer(x))
                return self.language_model.output_layer(x) + self.root_bias

        def run(enabled):
            torch.manual_seed(99)
            model = Model().bfloat16()
            native_units = (model.vision_model, model.language_model.output_layer, model)
            for unit in (*model.language_model.decoder.layers, *native_units):
                fully_shard(unit, mesh=mesh)
            all_units = tuple(u for u in model.modules() if isinstance(u, ce.FSDPModule))
            native_comms = {u: u._get_fsdp_state()._fsdp_param_groups[0]._all_gather_comm for u in all_units}
            if enabled:
                def gloo_init(comm, group, device):
                    comm.rank, comm.group, comm.device, comm.pool = rank, group, torch.device("cpu"), None

                with (patch.object(torch.cuda, "current_device", return_value=0),
                      patch.object(ce.CopyEngineAllGather, "__init__", gloo_init)):
                    ce.install_copy_engine_all_gather(model, group)
                for unit in all_units:
                    current = unit._get_fsdp_state()._fsdp_param_groups[0]._all_gather_comm
                    if unit in model.language_model.decoder.layers:
                        assert isinstance(current, ce.CopyEngineAllGather)
                    else:
                        assert current is native_comms[unit]
            torch.manual_seed(126 + rank)
            observations = []
            optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
            with (patch.object(torch.cuda, "use_mem_pool", return_value=nullcontext()),
                  patch.object(ce.symm_mem, "rendezvous") as register,
                  patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
                  patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as scatter):
                for _ in range(2):
                    x = torch.randn(4, 12, dtype=torch.bfloat16, requires_grad=True)
                    y = model(x)
                    y.float().square().sum().backward()
                    observations.extend((y.detach().clone(), x.grad.clone()))
                    observations.extend(p.grad.to_local().clone() for p in model.parameters())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    observations.extend(p.to_local().detach().clone() for p in model.parameters())
            return observations, gather.call_count, scatter.call_count, register.call_count

        reference, ag, rs, registered = run(False)
        result, test_ag, test_rs, test_registered = run(True)
        assert ag == test_ag > test_registered > 0 and rs == test_rs > 0 and registered == 0
        for actual, expected in zip(result, reference, strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_native_gloo_forward_gradients_and_updates(tmp_path):
    torch.multiprocessing.spawn(_gloo_compare, args=((tmp_path / "pg").as_uri(),), nprocs=2)
