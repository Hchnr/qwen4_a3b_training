import pytest


def test_config_only_fsdp_checkpoint_loads_metadata_without_legacy_args(tmp_path):
    pytest.importorskip("torch")
    import torch.distributed.checkpoint as dcp

    from qwen4_train.megatron.fsdp import _load_fsdp_metadata

    metadata = {"iteration": 20, "checkpoint_version": 3.1}
    dcp.save(metadata, checkpoint_id=tmp_path)
    (tmp_path / "run_config.yaml").write_text("checkpoint: {}\n")

    probe = dict.fromkeys(("args", *metadata))
    _load_fsdp_metadata(dcp.load, state_dict=probe, checkpoint_id=tmp_path)
    assert probe == metadata

    with pytest.raises(dcp.CheckpointException, match="Missing key.*model"):
        _load_fsdp_metadata(dcp.load, {"model": None}, checkpoint_id=tmp_path)
