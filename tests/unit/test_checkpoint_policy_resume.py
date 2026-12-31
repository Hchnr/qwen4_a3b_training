from copy import deepcopy

import pytest

from qwen_sft.train import _validate_resume_snapshot, parse_args


def test_checkpoint_policy_resume_preserves_replay_contract():
    old_sha, new_sha = "a" * 64, "b" * 64
    saved = {
        "settings": {
            "data": {"dialogue": {"plan_sha256": "original-plan"}},
            "train": {"save_interval": 300, "global_batch_size": 392},
        },
        "code_sha256": old_sha, "config_sha256": "old", "backend": "torch_fsdp2", "world_size": 56,
    }
    current = deepcopy(saved)
    current.update(code_sha256=new_sha, config_sha256="new")
    current["settings"]["train"].update(save_interval=100, checkpoint_keep_last=3, checkpoint_keep_every=1000)
    _validate_resume_snapshot(saved, current, old_sha, new_sha)
    with pytest.raises(ValueError, match="differ from the original"):
        _validate_resume_snapshot(saved, current)
    with pytest.raises(ValueError, match="approved source digests"):
        _validate_resume_snapshot(saved, current, old_sha, "c" * 64)
    current["settings"]["data"]["dialogue"]["plan_sha256"] = "different-plan"
    with pytest.raises(ValueError, match="replay contract"):
        _validate_resume_snapshot(saved, current, old_sha, new_sha)


def test_checkpoint_policy_migration_requires_a_resume_and_both_digests():
    with pytest.raises(SystemExit, match="2"):
        parse_args(["--config", "settings.toml", "--out", "run", "--init", "weights",
                    "--resume-checkpoint-policy-from-code-sha", "a" * 64,
                    "--resume-checkpoint-policy-to-code-sha", "b" * 64])
