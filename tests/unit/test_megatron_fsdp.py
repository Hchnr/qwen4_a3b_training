import pytest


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
