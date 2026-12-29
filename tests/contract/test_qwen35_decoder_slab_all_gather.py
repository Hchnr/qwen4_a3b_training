"""CPU lease checks and a two-rank native FSDP2 lifecycle control."""

from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.config import load_run_settings
from qwen_sft.megatron import decoder_slab_all_gather as slab


def test_slab_recipe_and_launch_guards(monkeypatch):
    configs = Path(__file__).resolve().parents[2] / "configs/run"
    original = load_run_settings(
        configs / "qwen35_bf16_16128_g32_flashqla_core22_lrope_visionstack_headag_attn8_vgroup3_strided_gate_validate24.toml"
    )
    candidate = load_run_settings(configs / "qwen35_bf16_16128_g32_attn8_vgroup3_strided_gate_decoder_slab_validate24.toml")
    assert replace(candidate, train=replace(candidate.train, torch_fsdp2_decoder_slab_all_gather=False)) == original
    assert "torch_fsdp2_decoder_slab_all_gather" not in original.snapshot_dict()["train"]
    assert candidate.snapshot_dict()["train"]["torch_fsdp2_decoder_slab_all_gather"] is True
    for changes in (
        {"torch_fsdp2_copy_engine_all_gather": True},
        {"torch_fsdp2_forward_prefetch": True},
        {"torch_fsdp2_accumulate_dense_layers": 1},
        {"torch_fsdp2_keep_params": True},
        {"compile_vlm": True},
    ):
        with pytest.raises(ValueError):
            replace(candidate, train=replace(candidate.train, **changes)).validate()

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(torch, "__version__", slab._TORCH_VERSION)
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: slab._NCCL_VERSION)
    monkeypatch.delenv("NCCL_LAUNCH_ORDER_IMPLICIT", raising=False)
    monkeypatch.delenv("NCCL_WIN_ENABLE", raising=False)
    monkeypatch.setenv("NCCL_CTA_POLICY", "0")
    with pytest.raises(ValueError, match="only on the dedicated"):
        slab.configure_decoder_slab_process()
    monkeypatch.delenv("NCCL_CTA_POLICY")
    slab.configure_decoder_slab_process()
    assert slab.os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] == "1"
    assert "NCCL_CTA_POLICY" not in slab.os.environ


def test_slab_consumer_events_and_identity():
    stream = Mock()
    slabs = [torch.empty(32, dtype=torch.bfloat16) for _ in range(2)]
    pool = slab._SlabPool(slabs, (32, 16), lambda: stream)

    def take(owner, size):
        view = pool.allocate(owner, (size,), torch.bfloat16, slabs[0].device)
        output = view.view(-1)  # The dispatcher may return a different wrapper.
        pool.launch(owner, output)
        return view, output

    with pytest.raises(RuntimeError, match="order changed"):
        take(1, 16)
    with pytest.raises(RuntimeError, match="payload changed"):
        take(0, 16)

    original_view, first = take(0, 32)
    _, second = take(1, 16)
    assert first.data_ptr() == slabs[0].data_ptr() and second.data_ptr() == slabs[1].data_ptr()
    with pytest.raises(RuntimeError, match="overflow"):
        take(1, 16)
    with pytest.raises(RuntimeError, match="Unknown or already released"):
        pool.consume(0, original_view)

    group = SimpleNamespace(_all_gather_result=SimpleNamespace(all_gather_output=first))

    def native():
        stream.record_event.assert_not_called()
        group._all_gather_result = None
        return "native result"

    finish = slab._after_native_consumer(native, group, pool, 0)
    assert finish() == "native result"
    stream.record_event.assert_called_once()
    _, third = take(1, 16)
    assert third.data_ptr() == first.data_ptr()
    stream.wait_event.assert_called_once_with(stream.record_event.return_value)
    with pytest.raises(RuntimeError, match="Unknown or already released"):
        pool.consume(0, first)
    pool.consume(1, second)
    pool.consume(1, third)
    _, fourth = take(0, 32)
    assert fourth.data_ptr() == second.data_ptr()
    pool.consume(0, fourth)
    pool.check_drained()



def test_teardown_waits_for_leases_and_deregisters_before_destroy(monkeypatch):
    calls = []
    slabs = [torch.empty(32, dtype=torch.bfloat16) for _ in range(2)]
    slab_refs = [weakref.ref(tensor) for tensor in slabs]
    stream = Mock()
    pool = slab._SlabPool(slabs, (32,), lambda: stream)
    selected = SimpleNamespace(_all_gather_result=None, comm_ctx=SimpleNamespace(all_gather_state=None))
    other_state = SimpleNamespace(all_gather_result=SimpleNamespace(all_gather_output=torch.zeros(32)))
    other = SimpleNamespace(_all_gather_result=None, comm_ctx=SimpleNamespace(all_gather_state=other_state))
    groups = (selected, other)
    group = object()
    device = torch.device("cpu")

    class Window:
        def __del__(self):
            calls.append("deregister")

    windows = [Window(), Window()]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: calls.append("synchronize"))
    monkeypatch.setattr(dist, "barrier", lambda **_: calls.append("barrier"))

    def destroy(comm):
        assert comm is group
        assert not windows and not slabs and not pool.slots
        assert all(ref() is None for ref in slab_refs)
        calls.append("destroy")

    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    first = pool.allocate(0, (32,), torch.bfloat16, device)
    pool.launch(0, first)
    with pytest.raises(RuntimeError, match="leases still outstanding"):
        slab._close_decoder_slabs(pool, groups, slabs, windows, group, device)
    assert not calls and all(ref() is not None for ref in slab_refs)
    pool.consume(0, first)
    selected.comm_ctx.all_gather_state = SimpleNamespace(
        all_gather_result=SimpleNamespace(all_gather_output=first),
    )
    del first
    second = pool.allocate(0, (32,), torch.bfloat16, device)
    pool.launch(0, second)
    pool.consume(0, second)
    selected._all_gather_result = SimpleNamespace(all_gather_output=second)
    del second
    with pytest.raises(RuntimeError, match="Native FSDP still owns"):
        slab._close_decoder_slabs(pool, groups, slabs, windows, group, device)
    assert not calls and len(windows) == len(slabs) == 2
    selected._all_gather_result = None
    slab._close_decoder_slabs(pool, groups, slabs, windows, group, device)
    assert calls == ["synchronize", "barrier", "deregister", "deregister", "barrier", "destroy"]
    assert selected.comm_ctx.all_gather_state is None
    assert other.comm_ctx.all_gather_state is other_state


class _CPUStream:
    def wait_event(self, event):
        assert event is not None

    def record_event(self):
        return object()


def _cpu_lifecycle(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        gather_group = dist.new_group(ranks=[0, 1], backend="gloo")

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision = nn.Linear(12, 12)
                self.layers = nn.ModuleList((nn.Linear(12, 16), nn.Linear(16, 8)))
                self.head = nn.Linear(8, 8)

            def forward(self, inputs):
                inputs = self.vision(inputs)
                for layer in self.layers:
                    inputs = torch.nn.functional.silu(layer(inputs))
                return self.head(inputs)

        def run(use_slabs):
            torch.manual_seed(193)
            model = Model().bfloat16()
            for unit in (model.vision, *model.layers, model.head, model):
                fully_shard(unit, mesh=mesh, reshard_after_forward=True)
            model.layers[1].set_modules_to_backward_prefetch([model.layers[0]])
            model.head.set_modules_to_backward_prefetch([model.head])
            groups = tuple(layer._get_fsdp_state()._fsdp_param_groups[0] for layer in model.layers)
            sizes = [2 * sum(param._sharded_param_data.numel() for param in g.fsdp_params) for g in groups]
            stream = _CPUStream()
            pool = slab._SlabPool([torch.empty(max(sizes), dtype=torch.bfloat16) for _ in range(2)],
                                  sizes, lambda: stream)

            with ExitStack() as stack:
                if use_slabs:
                    for i, (layer, group) in enumerate(zip(model.layers, groups)):
                        slab._attach_owner(stack, layer, group,
                                           slab._DecoderSlabAllGather(pool, i, dist.group.WORLD, gather_group))
                opt = torch.optim.SGD(model.parameters(), lr=0.03125)
                results = []
                for _ in range(2):
                    opt.zero_grad()
                    for micro in range(4):
                        inputs = (torch.arange(48).view(4, 12) / 128 + rank + micro / 16).bfloat16()
                        result = model(inputs).float().sum()
                        result.backward()
                        results.append(result.detach())
                    results.extend(p.grad.to_local().clone() for p in model.parameters())
                    opt.step()
                    results.extend(p.to_local().detach().clone() for p in model.parameters())
                if use_slabs:
                    assert pool.ordinal == 32
                    pool.check_drained()
            return results

        original, candidate = run(False), run(True)
        assert len(original) == len(candidate)
        for a, b in zip(original, candidate):
            assert torch.equal(a, b)

        # Native finalize_backward must release an explicitly prefetched result
        # that was never materialized by wait_for_unshard.
        layer = fully_shard(nn.Linear(8, 8).bfloat16(), mesh=mesh, reshard_after_forward=True)
        layer(torch.ones(4, 8, dtype=torch.bfloat16)).float().sum().backward()
        group = layer._get_fsdp_state()._fsdp_param_groups[0]
        size = 2 * sum(param._sharded_param_data.numel() for param in group.fsdp_params)
        stream = _CPUStream()
        pool = slab._SlabPool([torch.empty(size, dtype=torch.bfloat16) for _ in range(2)], (size,), lambda: stream)
        with ExitStack() as stack:
            slab._attach_owner(stack, layer, group, slab._DecoderSlabAllGather(pool, 0, dist.group.WORLD, gather_group))
            for _ in range(2):
                group.unshard()
                assert group._all_gather_result is not None
                group.finalize_backward()
                assert group._all_gather_result is None
            pool.check_drained()
        dist.destroy_process_group(gather_group)
    finally:
        dist.destroy_process_group()


def test_native_fsdp_gloo_lifecycle(tmp_path):
    torch.multiprocessing.spawn(_cpu_lifecycle, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


@pytest.mark.parametrize("save,load", [(None, None), ("save", None), (None, "resume"), ("save", "resume")])
def test_decoder_slab_checkpoint_guard(save, load):
    from qwen_sft.megatron.fsdp import _validate_decoder_slab_checkpoint

    checkpoint = SimpleNamespace(save=save, load=load, pretrained_checkpoint="initial_weights")
    _validate_decoder_slab_checkpoint(False, checkpoint)
    if save or load:
        with pytest.raises(ValueError, match="checkpoint save and resume"):
            _validate_decoder_slab_checkpoint(True, checkpoint)
    else:
        _validate_decoder_slab_checkpoint(True, checkpoint)


@pytest.mark.parametrize("exit_code,drained", [(0, True), (3, False), (None, False)])
def test_slab_exit_lifecycle(monkeypatch, exit_code, drained):
    class Group:
        def size(self): return 8
        def rank(self): return 0
        def _get_backend(self, device):
            return SimpleNamespace(options=SimpleNamespace(is_high_priority_stream=False, _timeout=None))

    class Options:
        def __init__(self, **kwargs): self.config = SimpleNamespace(cta_policy=None)

    shard, gather = Group(), Group()
    buckets = slab._EXPECTED_BUCKETS
    sizes = [s for block in range(32) for s in (buckets[2] if block % 4 == 3 else buckets[1], buckets[0])]
    layouts = iter(sizes)
    monkeypatch.setenv("NCCL_LAUNCH_ORDER_IMPLICIT", "1")
    monkeypatch.setattr(slab, "_owner_layout", lambda layer, group: (object(), (((), next(layouts) // 8),)))
    monkeypatch.setattr(slab.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(slab.dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(slab.dist, "ProcessGroupNCCL", SimpleNamespace(Options=Options, NCCL_CTA_POLICY_ZERO=0))
    monkeypatch.setattr(slab.dist, "get_process_group_ranks", lambda group: list(range(8)))
    monkeypatch.setattr(slab.dist, "new_group", lambda **kwargs: gather)
    monkeypatch.setattr(slab.dist, "all_gather_object", lambda outputs, item, **kwargs: outputs.__setitem__(slice(None), [item] * 8))
    monkeypatch.setattr(slab.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(slab.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(slab.torch.cuda, "get_device_name", lambda device: "H100")
    monkeypatch.setattr(slab.symm_mem, "set_backend", lambda backend: None)
    buf = lambda: SimpleNamespace(numel=lambda: 4, element_size=lambda: 2)
    monkeypatch.setattr(slab.symm_mem, "_SymmetricMemory", SimpleNamespace(empty_strided_p2p=lambda *a: buf()))
    monkeypatch.setattr(slab.symm_mem, "rendezvous", lambda *a, **k: object())
    monkeypatch.setattr(slab, "_SlabPool", lambda *a: SimpleNamespace(launches=[]))
    monkeypatch.setattr(slab, "_attach_owner", lambda *a: None)
    close = Mock()
    monkeypatch.setattr(slab, "_close_decoder_slabs", close)
    monkeypatch.setattr(slab, "_failed_registrations", [])

    error = RuntimeError("in-flight") if exit_code is None else SystemExit(exit_code)
    with pytest.raises(type(error)):
        with slab.decoder_slab_all_gather(list(range(64)), shard):
            raise error
    assert close.call_count == int(drained)
    assert len(slab._failed_registrations) == int(not drained)
    if not drained:
        assert slab._failed_registrations[0][0] is gather
        assert len(slab._failed_registrations[0][1]) == 2
        assert len(slab._failed_registrations[0][2]) == 2
