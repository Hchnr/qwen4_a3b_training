"""The long experimental horizon requires both explicit isolation flags."""
import pytest
from qwen_sft.megatron.head_residency_integration import validate_isolated_horizon


def test_horizon_fails_closed():
    pilot={'QWEN35_HEAD_RESIDENCY_PILOT':'1'}
    for steps in (1,2,3):validate_isolated_horizon(steps,pilot)
    validate_isolated_horizon(24,{**pilot,'QWEN35_HEAD_RESIDENCY_SCREEN24':'1'})
    for steps,env in [(24,pilot),(24,{'QWEN35_HEAD_RESIDENCY_SCREEN24':'1'}),
                      (4,pilot),(25,{**pilot,'QWEN35_HEAD_RESIDENCY_SCREEN24':'1'}),
                      (3,{**pilot,'QWEN35_HEAD_RESIDENCY_SCREEN24':'1'}),(24,{})]:
        with pytest.raises(RuntimeError):validate_isolated_horizon(steps,env)


def test_screen_changes_only_head_setting():
    from qwen_sft.config import load_run_settings
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/'configs/run'
    a=load_run_settings(root/'qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_validate24.toml').snapshot_dict()
    b=load_run_settings(root/'qwen35_bf16_16128_g32_headparam_screen24.toml').snapshot_dict()
    assert b['train'].pop('torch_fsdp2_retain_output_parameters') is True
    assert a==b
