import pytest


def test_dense_dialogue_dcp_restores_lazy_adam_and_bias_steps(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import torch.distributed.checkpoint as dcp

    from qwen_sft.megatron.fsdp import _dense_dialogue_adam_resume

    class Owner:
        is_stub_optimizer = False

        def state_dict(self, is_loading=False):
            assert is_loading
            return {
                "optimizer": {
                    "param_groups": [{"params": [i]} for i in range(2)],
                    "state": {i: {"exp_avg": torch.zeros(2), "exp_avg_sq": torch.zeros(2)}
                              for i in range(2)},
                },
                "fp32_from_fp16_params": [[torch.zeros(2)], [torch.zeros(2)]],
            }

    class Chain:
        def __init__(self):
            self.chained_optimizers = [Owner()]
            self.native = {}

        def state_dict(self):
            return self.native

        def load_state_dict(self, state_dict):
            self.native = state_dict
            self.param_groups = state_dict["optimizer"]["param_groups"]

    native = SimpleNamespace(ChainedOptimizer=Chain, Float16OptimizerWithFloat16Params=Owner)
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer.optimizer", native)
    chain = Chain()
    saved = Owner().state_dict(is_loading=True)
    for i, group in enumerate(saved["optimizer"]["param_groups"]):
        group["step"] = 599  # One skipped update. Never infer Adam's step from iteration.
        saved["optimizer"]["state"][i]["exp_avg"].fill_(3 + i)
        saved["optimizer"]["state"][i]["exp_avg_sq"].fill_(10 + i)
        saved["fp32_from_fp16_params"][i][0].fill_(20 + i)
    dcp.save({"optimizer": saved, "iteration": 600}, checkpoint_id=tmp_path)
    with _dense_dialogue_adam_resume():
        assert chain.state_dict() is chain.native
        state = {"optimizer": chain.state_dict(is_loading=True), "iteration": 0}
        with pytest.raises(ValueError, match="Incomplete"):
            chain.load_state_dict(state["optimizer"])
        dcp.load_state_dict(state, dcp.FileSystemReader(tmp_path), no_dist=True)
        chain.load_state_dict(state["optimizer"])
        assert [g["step"] for g in chain.param_groups] == [599, 599]
        torch.testing.assert_close(chain.state_dict(), saved)
        chain.chained_optimizers.append(Owner())
        with pytest.raises(ValueError, match="single BF16"):
            chain.state_dict(is_loading=True)
    assert chain.state_dict() is chain.native
    with pytest.raises(TypeError):
        chain.state_dict(is_loading=True)


def test_config_only_fsdp_checkpoint_loads_metadata_without_legacy_args(tmp_path):
    pytest.importorskip("torch")
    import torch.distributed.checkpoint as dcp

    from qwen_sft.megatron.fsdp import _load_fsdp_metadata

    metadata = {"iteration": 20, "checkpoint_version": 3.1}
    dcp.save(metadata, checkpoint_id=tmp_path)
    (tmp_path / "run_config.yaml").write_text("checkpoint: {}\n")

    probe = dict.fromkeys(("args", *metadata))
    _load_fsdp_metadata(dcp.load, state_dict=probe, checkpoint_id=tmp_path)
    assert probe == metadata

    with pytest.raises(dcp.CheckpointException, match="Missing key.*model"):
        _load_fsdp_metadata(dcp.load, {"model": None}, checkpoint_id=tmp_path)


def test_config_only_torch_fsdp2_checkpoint_load_remains_strict(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.distributed.checkpoint as dcp

    from qwen_sft.megatron.fsdp import _load_fsdp_metadata, _load_torch_fsdp2_state

    saved = {
        "iteration": 4,
        "checkpoint_version": 3.1,
        "model": {"weight": torch.ones(2)},
        "optimizer": {"step": 4},
    }
    dcp.save(saved, checkpoint_id=tmp_path)
    (tmp_path / "run_config.yaml").write_text("checkpoint: {}\n")

    probe = {"args": None, "iteration": None}
    _load_fsdp_metadata(dcp.load, probe, checkpoint_id=tmp_path)
    assert probe == {"iteration": 4}

    restore = {
        "args": None,
        "iteration": 1,
        "checkpoint_version": None,
        "model": {"weight": torch.zeros(2)},
        "optimizer": {"step": 0},
    }
    load = _load_torch_fsdp2_state
    load(dcp.load_state_dict, restore, dcp.FileSystemReader(tmp_path), no_dist=True)
    assert restore.keys() == saved.keys()
    assert torch.equal(restore["model"]["weight"], saved["model"]["weight"])
    assert restore["optimizer"]["step"] == restore["iteration"] == 4

    restore["optimizer"]["moment"] = torch.zeros(2)
    with pytest.raises(dcp.CheckpointException, match="Missing key.*optimizer.moment"):
        load(dcp.load_state_dict, restore, dcp.FileSystemReader(tmp_path), no_dist=True)


@pytest.mark.parametrize(("stored_key", "save_key"), [
    ("qwen4_cpu_adamw_owners", "qwen4_cpu_adamw_owners"),
    ("cpu_adamw_owners", "cpu_adamw_owners"),
    ("qwen4_cpu_adamw_owners", "cpu_adamw_owners"),
])
def test_cpu_adamw_owner_key_is_preserved_on_load_and_selected_on_save(monkeypatch, tmp_path, stored_key, save_key):
    torch = pytest.importorskip("torch")
    import torch.distributed.checkpoint as dcp

    from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW, make_cpu_fsdp_optimizer

    class NativeOptimizer:
        def _param_to_group_meta(self):
            return {"weight": {"lr": self.optimizer.param_groups[0]["lr"]}}

        def _param_groups_from_group_meta(self, meta):
            return [meta["weight"]]

    def make_adapter(weight, owner_key, load_owner_key):
        cls = make_cpu_fsdp_optimizer(NativeOptimizer, owner_key=owner_key, load_owner_key=load_owner_key)
        adapter = cls.__new__(cls)
        adapter._param_to_fqn = {weight: "weight"}
        adapter.optimizer = CPUShardAdamW([weight], lr=0.1, weight_decay=0, betas=(0.9, 0.99), eps=1e-8)
        return adapter

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    initial = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    before = make_adapter(initial, stored_key, stored_key)
    dcp.save({"optimizer": before.sharded_state_dict({})}, checkpoint_id=tmp_path)
    destination = torch.nn.Parameter(torch.zeros_like(initial))
    after = make_adapter(destination, save_key, stored_key)
    restore = after.sharded_state_dict({}, is_loading=True)
    dcp.load({"optimizer": restore}, checkpoint_id=tmp_path)
    after.load_state_dict(restore)
    saved = after.sharded_state_dict({})
    assert {key for key in saved if key.endswith("_owners")} == {save_key}
    assert torch.equal(saved[save_key]["0"]["weight"]["master_param"], initial.float())


def _check_world_engram_constructor(rank, address):
    from datetime import timedelta
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.core import parallel_state

    from qwen_sft.megatron.ep_ngram import world_engram_rows

    dist.init_process_group("gloo", init_method=address, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        singleton = [dist.new_group([peer]) for peer in range(2)][rank]
        cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=True,
                              params_dtype=torch.bfloat16, perform_initialization=False)

        def embedding(rows):
            return FrozenEPNgramEmbedding(cfg, rows, 3, init_method=None,
                                         ep_group=singleton, expt_dp_group=dist.group.WORLD)

        with patch.object(parallel_state, "get_tensor_model_parallel_group", return_value=singleton):
            with world_engram_rows():
                placed = embedding(8)
                with pytest.raises(ValueError, match="divisible by EP size"):
                    embedding(7)
        assert placed.ep_group is dist.group.WORLD and placed.expt_dp_group is singleton
        assert placed.weight.shape == (4, 3)
        shard = placed.sharded_state_dict()["weight"]
        assert shard.global_shape == (8, 3)
        assert shard.global_offset == (rank * 4, 0)
        assert shard.replica_id == (0, 0, 0)

        with (
            patch.object(parallel_state, "get_tensor_model_parallel_group", return_value=dist.group.WORLD),
            world_engram_rows(),
            pytest.raises(ValueError, match="singleton tensor-parallel group"),
        ):
            embedding(8)

        default = embedding(8)
        assert default.ep_group is singleton and default.expt_dp_group is dist.group.WORLD
        assert default.weight.shape == (8, 3)
    finally:
        dist.destroy_process_group()


def test_world_engram_uses_independent_row_owners(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is required for the CPU rank topology check")
    torch.multiprocessing.spawn(_check_world_engram_constructor, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


@pytest.mark.parametrize(("hybrid", "size"), [(False, 16), (True, 4), (True, 64)])
def test_qwen4_cross_node_shards_require_supported_hsdp(hybrid, size):
    pytest.importorskip("torch")
    from qwen_sft.megatron.fsdp import _torch_fsdp2_expert_meshes

    with pytest.raises(ValueError, match="HSDP with shard size 16 or 32"):
        with _torch_fsdp2_expert_meshes(hybrid_shard=hybrid, retain_expert_layers=0, dense_shard_size=size):
            pytest.fail("invalid mesh reached the training wrapper")


def test_qwen4_forward_prefetch_schedules_do_not_overwrite_one_another():
    pytest.importorskip("torch")
    from qwen_sft.megatron.fsdp import _torch_fsdp2_expert_meshes

    with pytest.raises(ValueError, match="mutually exclusive"):
        with _torch_fsdp2_expert_meshes(
            hybrid_shard=True, retain_expert_layers=0, forward_prefetch=True, expert_prefetch=True,
        ):
            pytest.fail("conflicting prefetch policies reached the training wrapper")


@pytest.mark.parametrize(("method", "size", "starts"), [
    ("uniform", 4, {0, 4, 8}),
    ("uniform", 1, set(range(9))),
    ("block", 2, {0, 1, 2}),
    (None, None, {0}),
])
def test_qwen4_expert_prefetch_order_stays_within_replay_groups(method, size, starts):
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip("torch")
    from qwen_sft.megatron.fsdp import _torch_fsdp2_prefetch_qwen4_experts

    config = SimpleNamespace(recompute_granularity="full" if method else None,
                             recompute_method=method, recompute_num_layers=size)
    layers = [Mock() for _ in range(9)]
    _torch_fsdp2_prefetch_qwen4_experts(SimpleNamespace(config=config, layers=layers))
    for i, layer in enumerate(layers):
        if i in starts:
            layer.set_modules_to_forward_prefetch.assert_called_once_with([layer.mlp.experts])
        else:
            layer.set_modules_to_forward_prefetch.assert_not_called()
        prefetch = layer.mlp.experts.set_modules_to_forward_prefetch
        if i + 1 == len(layers) or i + 1 in starts:
            prefetch.assert_not_called()
        else:
            prefetch.assert_called_once_with([layers[i + 1], layers[i + 1].mlp.experts])


def test_qwen4_expert_prefetch_cpu_fsdp_replay_preserves_gradients():
    from copy import deepcopy
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from torch import distributed as dist, nn
    from torch.distributed.fsdp import fully_shard
    from torch.utils.checkpoint import checkpoint

    from qwen_sft.megatron.fsdp import _torch_fsdp2_prefetch_qwen4_experts

    if not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("Requires an isolated CPU process group")

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = nn.Linear(8, 8)
            self.mlp = nn.Module()
            self.mlp.experts = nn.Linear(8, 8)

        def forward(self, x):
            return self.mlp.experts(self.dense(x))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(recompute_granularity="full", recompute_method="uniform",
                                          recompute_num_layers=2)
            self.layers = nn.ModuleList(Layer() for _ in range(5))

        def forward(self, x):
            for start in range(0, len(self.layers), 2):
                def group(x, start=start):
                    for layer in self.layers[start:start + 2]:
                        x = layer(x)
                    return x

                x = checkpoint(group, x, use_reentrant=True)
            return x

    dist.init_process_group("gloo", world_size=1, rank=0, store=dist.HashStore())
    try:
        mesh = dist.DeviceMesh("cpu", [0])
        reference = Decoder()
        model = deepcopy(reference)
        for layer in model.layers:
            fully_shard(layer.mlp.experts, mesh=mesh)
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        _torch_fsdp2_prefetch_qwen4_experts(model)
        for _ in range(2):
            x = torch.randn(4, 8, requires_grad=True)
            expected = reference(x.detach().clone().requires_grad_())
            actual = model(x)
            torch.testing.assert_close(actual, expected)
            expected.sum().backward()
            actual.sum().backward()
            for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(param.grad.to_local(), ref.grad)
            for layer in model.layers:
                for owner in (layer, layer.mlp.experts):
                    for group in owner._get_fsdp_state()._fsdp_param_groups:
                        assert group._all_gather_result is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("hybrid", "size"), [(False, None), (True, None), (True, 16), (True, 32)])
def test_qwen4_dense_shards_preserve_expert_and_engram_owners(monkeypatch, hybrid, size):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    torch = pytest.importorskip("torch")
    from qwen_sft.megatron import fsdp

    rank = 13
    world = list(range(128))
    ep, edp, tp = world[8:16], world[5::8], [rank]
    state = SimpleNamespace(
        get_data_parallel_group=lambda **kw: world,
        get_expert_model_parallel_group=lambda: ep,
        get_expert_data_parallel_group=lambda: edp,
        get_tensor_model_parallel_group=lambda: tp,
    )
    placements = [(f"node-{i // 8}", str(i % 8), "8") for i in world]
    monkeypatch.setenv("LOCAL_RANK", str(rank % 8))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(fsdp, "socket", SimpleNamespace(gethostname=lambda: "node-1"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: len(world))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: group)

    def gather(result, local):
        assert local == placements[rank]
        result[:] = placements

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    build = Mock(return_value=object())
    monkeypatch.setattr(torch.distributed.device_mesh, "init_device_mesh", build)
    meshes = SimpleNamespace(from_group=lambda group, device, *args, **kwargs: group)
    monkeypatch.setattr(fsdp, "DeviceMesh", meshes)
    delay = Mock()
    monkeypatch.setattr(fsdp, "_torch_fsdp2_delay_global_reduce", delay)

    class Expert(torch.nn.Identity):
        pass

    class Engram(torch.nn.Identity):
        pass

    class Wrapper:
        def __init__(self, config, ddp_config, module, process_group=None):
            self.device_mesh = native.DeviceMesh.from_group(process_group, "cuda")
            native.fully_shard(module, mesh=self.device_mesh)

    def shard(module, *, mesh, reshard_after_forward=True):
        module.sharding = (mesh, reshard_after_forward)

    native = SimpleNamespace(TorchFullyShardedDataParallel=Wrapper, fully_shard=shard, DeviceMesh=meshes)
    modules = {
        "megatron.core": SimpleNamespace(parallel_state=state),
        "megatron.core.distributed": SimpleNamespace(torch_fully_sharded_data_parallel=native),
        "megatron.core.transformer.moe.experts": SimpleNamespace(TEGroupedMLP=Expert),
        "megatron.core.utils": SimpleNamespace(unwrap_model=lambda model: model),
        "megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding":
            SimpleNamespace(FrozenEPNgramEmbedding=Engram),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    with fsdp._torch_fsdp2_expert_meshes(hybrid_shard=hybrid, retain_expert_layers=0, dense_shard_size=size):
        for _ in range(2):
            model = torch.nn.Sequential(Expert(), Engram())
            wrapper = Wrapper(None, None, model, process_group=world)
            assert model[0].sharding == (edp, True)
            assert model[1].sharding == (tp, False)
            dense = build.return_value if size else ([edp, ep] if hybrid else world)
            assert model.sharding == (dense, True)
            if size:
                assert wrapper.device_mesh is dense
            if hybrid:
                delay.assert_called_once_with(model, hybrid_shard=True, resident_units=())
                delay.reset_mock()
            else:
                delay.assert_not_called()
        if size:
            build.assert_called_once_with("cuda", (128 // size, size), mesh_dim_names=("replicate", "shard"))
            with pytest.raises(RuntimeError, match="ordinary DP to cover WORLD"):
                Wrapper(None, None, torch.nn.Identity(), process_group=ep)
            state.get_expert_model_parallel_group = lambda: world[:8]
            with pytest.raises(ValueError, match="node-local EP"):
                Wrapper(None, None, torch.nn.Identity(), process_group=world)
        else:
            build.assert_not_called()


@pytest.mark.parametrize("accumulation", [7, 8, 16])
def test_hybrid_fsdp2_syncs_on_last_accumulated_microbatch(monkeypatch, accumulation):
    torch = pytest.importorskip("torch")
    calculator = pytest.importorskip("megatron.core.num_microbatches_calculator")

    from qwen_sft.megatron.fsdp import _torch_fsdp2_delay_global_reduce

    monkeypatch.setattr(calculator, "get_num_microbatches", lambda: accumulation)

    class Expert(torch.nn.Identity):
        def __init__(self):
            super().__init__()
            self.gradient_sync = []
            self.reshard = []

        def set_requires_gradient_sync(self, enabled, *, recurse):
            assert not recurse
            self.gradient_sync.append(enabled)

        def set_reshard_after_backward(self, enabled, *, recurse):
            assert not recurse
            self.reshard.append(enabled)

    class Model(torch.nn.Identity):
        def __init__(self):
            super().__init__()
            self.expert = Expert()
            self.all_reduce = []

        def set_requires_all_reduce(self, enabled):
            self.all_reduce.append(enabled)

    model = Model()
    value = torch.ones(())
    dense = Expert()
    _torch_fsdp2_delay_global_reduce(model, resident_units=(dense, model.expert))
    for _ in range(2):
        for _ in range(accumulation - 1):
            model(value)
        with torch.no_grad():
            model(value)
        model(value)

    expected = ([False] * (accumulation - 1) + [True]) * 2
    assert model.all_reduce == expected
    assert model.expert.gradient_sync == expected
    assert model.expert.reshard == expected
    assert dense.gradient_sync == dense.reshard == expected


@pytest.mark.parametrize("bf16_moments", [False, True])
def test_fsdp2_master_remainders_keep_fp32_gradients_through_update(monkeypatch, bf16_moments):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    native = pytest.importorskip("megatron.core.optimizer")
    te = pytest.importorskip("transformer_engine.pytorch.optimizers")

    from qwen_sft.megatron.fsdp import _torch_fsdp2_adam_storage

    parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))

    class Adam:
        def __init__(self, **kwargs):
            self.options = kwargs

    class ShardWrapper:
        def __init__(self, adam, config, init_state_fn):
            self.config = config

        def get_parameters(self):
            return [parameter]

        def step_with_ready_grads(self):
            assert parameter.decoupled_grad.dtype == torch.float32
            torch.testing.assert_close(parameter.decoupled_grad, torch.tensor([2.0, 3.0]))
            return True

    original_wrapper = native.Float16OptimizerWithFloat16Params
    monkeypatch.setattr(native, "FP32Optimizer", ShardWrapper)
    monkeypatch.setattr(native, "Adam", Adam)
    monkeypatch.setattr(te, "FusedAdam", Adam)
    config = SimpleNamespace(bf16=True, use_distributed_optimizer=False, use_precision_aware_optimizer=False)
    with _torch_fsdp2_adam_storage(bf16_moments=bf16_moments, master_remainders=True):
        fused = native.Adam()
        assert fused.options == {
            "master_weights": True, "store_param_remainders": True, "master_weight_dtype": torch.float32,
            "use_decoupled_grad": True,
            **({"exp_avg_dtype": torch.bfloat16, "exp_avg_sq_dtype": torch.bfloat16} if bf16_moments else {}),
        }
        wrapped = native.Float16OptimizerWithFloat16Params(fused, config, None, None)
        assert wrapped.config.use_precision_aware_optimizer and not config.use_precision_aware_optimizer
        parameter.grad = torch.tensor([2.0, 3.0], dtype=torch.bfloat16)
        assert not wrapped.prepare_grads()
        assert parameter.grad is None
        assert wrapped.step_with_ready_grads()
        assert parameter.decoupled_grad is None
    assert native.Adam is Adam
    assert native.Float16OptimizerWithFloat16Params is original_wrapper
