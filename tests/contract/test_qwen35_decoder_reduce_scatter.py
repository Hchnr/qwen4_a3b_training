"""Validate FSDP2 group routing, reduction scale, and native checkpointed backward."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter
from torch.utils.checkpoint import checkpoint

from qwen_sft.config import load_run_settings
from qwen_sft.megatron import decoder_reduce_scatter as rs, decoder_slab_all_gather as ce


def test_decoder_rs_recipe_is_single_variable():
    path = Path(__file__).resolve().parents[2] / "configs/run"
    name = "qwen35_bf16_16128_g32_core24_attn8_vgroup3_strided_gate_dynamo16_decoder_slab"
    baseline = load_run_settings(path / f"{name}_validate24.toml")
    key = "torch_fsdp2_decoder_reduce_scatter_max_ctas"
    assert key not in baseline.snapshot_dict()["train"]
    for cap in (16, 12):
        candidate = load_run_settings(path / f"{name}_rs_cap{cap}_validate24.toml")
        assert replace(candidate, train=replace(candidate.train, **{key: None})) == baseline
        assert candidate.snapshot_dict()["train"][key] == cap
        with pytest.raises(ValueError, match="CTA cap and decoder slab"):
            replace(candidate, train=replace(candidate.train, torch_fsdp2_decoder_slab_all_gather=False)).validate()
    for invalid in (True, 0, 8, 24):
        with pytest.raises(ValueError, match="CTA cap and decoder slab"):
            replace(baseline, train=replace(baseline.train, **{key: invalid})).validate()


def test_resize_and_order_fail_closed_and_forward_op_unchanged():
    source = SimpleNamespace(size=lambda: 2)
    target = object()
    order = rs._DecoderReduceOrder((16, 32))
    first = rs._DecoderReduceScatter(1, order, source, target)
    later = rs._DecoderReduceScatter(0, order, source, target)
    input_tensor = torch.empty(32, dtype=torch.bfloat16)
    output_tensor = torch.empty(16, dtype=torch.bfloat16)
    op = dist.ReduceOp.AVG
    with patch.object(DefaultReduceScatter, "__call__", new_callable=Mock) as native:
        with pytest.raises(RuntimeError, match="order changed"):
            later(output_tensor, input_tensor, source, op)
        with pytest.raises(RuntimeError, match="group or payload"):
            first(output_tensor, input_tensor, target, op)
        with pytest.raises(RuntimeError, match="group or payload"):
            first(output_tensor, input_tensor[:16], source, op)
        with pytest.raises(RuntimeError, match="group or payload"):
            first(output_tensor, input_tensor, source, op, async_op=True)
        with pytest.raises(RuntimeError, match="native AVG or SUM"):
            first(output_tensor, input_tensor, source, dist._make_nccl_premul_sum(0.25))
        native.assert_not_called()
        first(output_tensor, input_tensor, source, op)
        native.assert_called_once_with(output_tensor, input_tensor, target, op, False)
        with pytest.raises(RuntimeError, match="complete backward"):
            order.check_drained()
        later(output_tensor[:8], input_tensor[:16], source, dist.ReduceOp.AVG)
        order.check_drained()
        assert order.launches == [1, 1]


def test_rs_cleanup_runs_inside_ce_lifetime_and_skips_failed_peers(monkeypatch):
    events = []
    original = SimpleNamespace(size=lambda: 8, rank=lambda: 0)
    reduced = SimpleNamespace(rank=lambda: 0)
    device = torch.device("cuda:0")
    monkeypatch.setenv("NCCL_LAUNCH_ORDER_IMPLICIT", "1")
    for name in ("NCCL_MIN_CTAS", "NCCL_MAX_CTAS", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rs, "_failed_groups", [])
    monkeypatch.setattr(rs, "_new_capped_reduce_group", lambda *args: reduced)
    monkeypatch.setattr(dist, "get_backend", lambda _: "nccl")
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _: list(range(8)))
    monkeypatch.setattr(dist, "barrier", lambda **kwargs: events.append(("barrier", kwargs["group"])))
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "destroy_process_group", lambda group: events.append(("destroy", group)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: events.append("synchronize"))

    @contextmanager
    def install(layers, groups, order, *other):
        try:
            yield
            for owner in reversed(range(len(layers))):
                order.record(owner)
        finally:
            events.append("restore")

    monkeypatch.setattr(rs, "_install_decoder_reduce_scatter", install)
    args = ([None] * 64, [None] * 64, [64] * 64, original, device, 16)
    with rs.decoder_reduce_scatter(*args):
        events.append("train")
    events.append("retire_ce")
    assert events == [
        ("barrier", reduced), "train", "restore", "synchronize", ("barrier", reduced),
        ("destroy", reduced), "retire_ce",
    ]

    events.clear()
    with pytest.raises(RuntimeError, match="failed worker"), rs.decoder_reduce_scatter(*args):
        raise RuntimeError("failed worker")
    assert events == [("barrier", reduced), "restore"]
    assert rs._failed_groups == [reduced]


class _CPUStream:
    def wait_event(self, event):
        assert event is not None

    def record_event(self):
        return object()


class _ToyDecoder(nn.Module):
    def __init__(self, width, output_width, recompute):
        super().__init__()
        self.proj = nn.Linear(width, output_width)
        self.recompute = recompute
        self.calls = 0

    def _forward(self, inputs):
        self.calls += 1
        return torch.nn.functional.silu(self.proj(inputs))

    def forward(self, inputs):
        if self.recompute:
            return checkpoint(self._forward, inputs, use_reentrant=False)
        return self._forward(inputs)


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Linear(12, 12)
        self.units = nn.ModuleList((
            _ToyDecoder(12, 8, True), _ToyDecoder(8, 20, False),
            _ToyDecoder(20, 12, True), _ToyDecoder(12, 28, False),
        ))
        self.head = nn.Linear(28, 4)

    def forward(self, inputs):
        hidden = self.vision(inputs)
        for unit in self.units:
            hidden = unit(hidden)
        return self.head(hidden)


def _cpu_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=40))
    try:
        shard = dist.group.WORLD
        mesh = DeviceMesh.from_group(shard, "cpu")
        ag_group = dist.new_group(ranks=[0, 1], backend="gloo")
        rs_group = dist.new_group(ranks=[0, 1], backend="gloo")

        def run(redirect, *, wrong_scale=False):
            torch.manual_seed(331)
            model = _ToyModel().bfloat16()
            for module in (model.vision, *model.units, model.head, model):
                fully_shard(module, mesh=mesh, reshard_after_forward=True)
                # Gloo uses SUM with FSDP's native postdivide. NCCL AVG is
                # verified in the CUDA transport gate.
                module.set_force_sum_reduction_for_comms(True)
            for index, unit in enumerate(model.units[1:], 1):
                unit.set_modules_to_backward_prefetch([model.units[index - 1]])
            model.head.set_modules_to_backward_prefetch([model.head])
            groups = tuple(unit._get_fsdp_state()._fsdp_param_groups[0] for unit in model.units)
            sizes = [2 * sum(param._sharded_param_data.numel() for param in group.fsdp_params) for group in groups]
            pool = ce._SlabPool([torch.empty(max(sizes), dtype=torch.bfloat16) for _ in range(2)], sizes, _CPUStream)
            order = rs._DecoderReduceOrder(sizes)
            original_rs = rs._DecoderReduceScatter.__call__

            def corrupted(comm, output_tensor, *args, **kwargs):
                value = original_rs(comm, output_tensor, *args, **kwargs)
                output_tensor.mul_(2)
                return value

            results = []
            with ExitStack() as stack:
                for owner, (unit, group) in enumerate(zip(model.units, groups, strict=True)):
                    ce._attach_owner(stack, unit, group, ce._DecoderSlabAllGather(pool, owner, shard, ag_group))
                stack.enter_context(
                    rs._install_decoder_reduce_scatter(model.units, groups, order, shard, rs_group)
                    if redirect else nullcontext()
                )
                if wrong_scale:
                    stack.enter_context(patch.object(rs._DecoderReduceScatter, "__call__", corrupted))

                parameters = tuple(model.parameters())
                optimizer = torch.optim.AdamW(parameters, lr=0.01)
                for update in range(2):
                    optimizer.zero_grad()
                    totals = torch.zeros((), dtype=torch.float32)
                    for micro in range(4):
                        values = (torch.arange(48).view(4, 12) / 64 + rank / 2 + micro / 32).bfloat16()
                        prediction = model(values)
                        # Vary the supervised rows by rank and microbatch.
                        tokens = 2 + (rank + micro + update) % 3
                        loss = prediction[:tokens].float().square().sum()
                        loss.backward()
                        totals += tokens
                        results.append(prediction.detach())
                    dist.all_reduce(totals)
                    for param in parameters:
                        local = param.grad.to_local()
                        local.mul_(2 / totals)
                        results.append(local.clone())
                    optimizer.step()
                    results.extend(param.to_local().detach().clone() for param in parameters)

                assert [unit.calls for unit in model.units] == [16, 8, 16, 8]
                assert pool.launches == [16, 16, 16, 16]
                pool.check_drained()
                if redirect:
                    assert order.launches == [8, 8, 8, 8]
                    order.check_drained()
                for unit in (model.vision, model.head):
                    assert type(unit._get_fsdp_state()._fsdp_param_groups[0]._reduce_scatter_comm) is DefaultReduceScatter
            assert all(type(group._reduce_scatter_comm) is DefaultReduceScatter for group in groups)
            return results

        native = run(False)
        redirected = run(True)
        corrupt = run(True, wrong_scale=True)
        assert all(torch.equal(a, b) for a, b in zip(native, redirected, strict=True))
        assert any(not torch.equal(a, b) for a, b in zip(native, corrupt, strict=True))
        dist.destroy_process_group(rs_group)
        dist.destroy_process_group(ag_group)
    finally:
        dist.destroy_process_group()


def test_decoder_rs_and_slab_lifetimes_with_checkpointed_fsdp(tmp_path):
    torch.multiprocessing.spawn(_cpu_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
