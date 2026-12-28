"""Scope the experimental mixed-recompute gate to an explicit parity diagnostic."""
from dataclasses import replace
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings
from qwen_sft.train import _require_mixed_diagnostic_launch

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "run"
BASELINE = CONFIGS / "qwen35_bf16_24576_g24_flashqla_lrope_visionstack_ffn12_parity3_baseline.toml"
CANDIDATE = CONFIGS / "qwen35_bf16_24576_g24_flashqla_lrope_visionstack_ffn12_parity3_core6.toml"
CORE = (0, 2, 4, 48, 56, 60)


def test_only_selected_core_and_diagnostic_flag_differ():
    base, candidate = load_run_settings(BASELINE), load_run_settings(CANDIDATE)
    assert candidate == replace(base, train=replace(base.train, diagnostic_mixed_gdn_core_ffn=True,
                                                     gdn_core_recompute_positions=CORE))
    assert base.sft.sequence_length == 24576 and base.gradient_accumulation(base.ordinary_dp_size(8)) == 3
    assert base.train.train_iters == candidate.train.train_iters == 3
    assert not base.model.text_only and base.model.trainable == "all"
    assert base.data.fixed_sources == (27, 30, 52) and base.data.balance_fixed_packs
    assert base.sft.packing and base.sft.fixed_length_padding
    assert base.train.precision == "bf16" and base.train.fp8 is None and not base.train.optimizer_cpu_offload
    assert base.train.decoder_retain_mlp_layers == candidate.train.decoder_retain_mlp_layers == 12
    assert "diagnostic_mixed_gdn_core_ffn" not in base.snapshot_dict()["train"]
    assert candidate.snapshot_dict()["train"]["diagnostic_mixed_gdn_core_ffn"] is True


def test_old_32_ffn_guard_still_applies_without_opt_in():
    cfg = load_run_settings(BASELINE)
    with pytest.raises(ValueError, match="gdn_core_recompute_positions"):
        replace(cfg, train=replace(cfg.train, gdn_core_recompute_positions=CORE)).validate()


@pytest.mark.parametrize("group,changes", [
    ("train", {"diagnostic_mixed_gdn_core_ffn": 1}),
    ("train", {"train_iters": 4}),
    ("train", {"decoder_retain_mlp_layers": 16}),
    ("train", {"gdn_core_recompute_positions": ()}),
    ("train", {"decoder_retain_mixer_positions": (56,)}),
    ("train", {"attention_core_recompute_positions": (6,)}),
    ("train", {"fp8": "hybrid"}),
    ("train", {"fp8_param": True}),
    ("train", {"optimizer_cpu_offload": True}),
    ("train", {"torch_fsdp2_adam_master_remainders": False}),
    ("train", {"torch_fsdp2_bf16_adam_moments": True}),
    ("train", {"torch_fsdp2_vision_stack": False}),
    ("train", {"masked_head_chunk_rows": 2048}),
    ("train", {"gdn_flashqla": False}),
    ("train", {"recompute_retained_swiglu": False}),
    ("train", {"recompute_retained_ffn_norm": False}),
    ("train", {"compile_static": False}),
    ("train", {"micro_batch_size": 2}),
    ("train", {"global_batch_size": 32}),
    ("data", {"mode": "weighted", "fixed_sources": ()}),
    ("data", {"fixed_sources": (0,)}),
    ("data", {"compact_pack_padding": False}),
    ("data", {"host_vision_frame_offsets": False}),
    ("sft", {"pack_token_budget": 32256}),
    ("sft", {"fixed_length_padding": False}),
    ("model", {"text_only": True}),
    ("model", {"trainable": "last_block"}),
    ("parallel", {"tp": 2}),
    ("parallel", {"ep": 2}),
])
def test_diagnostic_rejects_out_of_scope_recipe(group, changes):
    candidate = load_run_settings(CANDIDATE)
    with pytest.raises(ValueError):
        replace(candidate, **{group: replace(getattr(candidate, group), **changes)}).validate()


def test_candidate_requires_unique_absolute_parity_dir_and_fresh_dp8(monkeypatch, tmp_path):
    candidate = load_run_settings(CANDIDATE)
    common = dict(validate_config=False, no_checkpoint=True, init=tmp_path, world_size=8, rank=0)
    monkeypatch.delenv("QWEN35_PARITY_DIR", raising=False)
    with pytest.raises(ValueError, match="QWEN35_PARITY_DIR"):
        _require_mixed_diagnostic_launch(candidate, **common)
    monkeypatch.setenv("QWEN35_PARITY_DIR", "relative/output")
    with pytest.raises(ValueError, match="QWEN35_PARITY_DIR"):
        _require_mixed_diagnostic_launch(candidate, **common)
    monkeypatch.setenv("QWEN35_PARITY_DIR", str(tmp_path))
    with pytest.raises(FileExistsError):
        _require_mixed_diagnostic_launch(candidate, **common)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing-target")
    monkeypatch.setenv("QWEN35_PARITY_DIR", str(dangling))
    with pytest.raises(FileExistsError):
        _require_mixed_diagnostic_launch(candidate, **common)
    # Another rank may enter after rank 0 creates the shared diagnostic directory.
    monkeypatch.setenv("QWEN35_PARITY_DIR", str(tmp_path))
    _require_mixed_diagnostic_launch(candidate, **{**common, "rank": 1})
    monkeypatch.setenv("QWEN35_PARITY_DIR", str(tmp_path / "new"))
    _require_mixed_diagnostic_launch(candidate, **common)
    for changes in ({"world_size": 4}, {"no_checkpoint": False}, {"init": None}):
        with pytest.raises(ValueError, match="fresh initialization"):
            _require_mixed_diagnostic_launch(candidate, **{**common, **changes})
    monkeypatch.delenv("QWEN35_PARITY_DIR")
    _require_mixed_diagnostic_launch(candidate, **{**common, "validate_config": True})
    # Defaults are unchanged for ordinary recipes, even if diagnostic launch settings are absent.
    _require_mixed_diagnostic_launch(load_run_settings(BASELINE), **{**common, "world_size": 1})
