from dataclasses import replace
from pathlib import Path

from qwen_sft.config import load_run_settings


def test_attention_candidate_changes_only_selected_mixer_replay():
    configs = Path(__file__).resolve().parents[2] / "configs/run"
    base = load_run_settings(configs / "qwen35_bf16_16128_g32_flashqla_core21_compact_lrope_visionstack_headag_validate24.toml")
    candidate = load_run_settings(configs / "qwen35_bf16_16128_g32_flashqla_core21_compact_lrope_visionstack_headag_attn4_probe8.toml")
    assert candidate == replace(base, train=replace(base.train, train_iters=8, save_interval=8,
                               attention_core_recompute_positions=(38, 46, 54, 62)))
