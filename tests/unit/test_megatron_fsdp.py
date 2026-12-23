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
