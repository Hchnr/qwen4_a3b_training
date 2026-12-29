"""Combination is a scoped single-variable configuration, not a numerical gate."""
from pathlib import Path
from qwen_sft.config import load_run_settings


def test_group3_pair_differs_only_by_head_residency():
    root=Path(__file__).resolve().parents[2]/'configs/run'
    a=load_run_settings(root/'qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_vgroup3_validate24.toml').snapshot_dict()
    b=load_run_settings(root/'qwen35_bf16_16128_g32_headparam_vgroup3_screen24.toml').snapshot_dict()
    assert a['train']['vision_recompute_group_size']==b['train']['vision_recompute_group_size']==3
    assert b['train'].pop('torch_fsdp2_retain_output_parameters') is True
    assert a==b
