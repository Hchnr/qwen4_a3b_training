from dataclasses import replace
from pathlib import Path

import pytest
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.deterministic_diagnostic import configure_deterministic_diagnostic, verify_deterministic_diagnostic


@pytest.fixture
def settings():
    root=Path(__file__).resolve().parents[2]
    return load_run_settings(root/'configs/run/qwen35_bf16_16128_pair_parity3_baseline.toml')


def test_opt_in_requires_workspace_and_preserves_default(settings, monkeypatch):
    old=torch.are_deterministic_algorithms_enabled()
    old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        monkeypatch.delenv('QWEN35_DETERMINISTIC_DIAG',raising=False)
        assert configure_deterministic_diagnostic(settings) is False
        assert not torch.are_deterministic_algorithms_enabled()
        monkeypatch.setenv('QWEN35_DETERMINISTIC_DIAG','1')
        monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG',raising=False)
        with pytest.raises(ValueError,match='CUBLAS_WORKSPACE_CONFIG'):
            configure_deterministic_diagnostic(settings)
        monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
        assert configure_deterministic_diagnostic(settings) is True
        verify_deterministic_diagnostic()
        torch.use_deterministic_algorithms(False)
        with pytest.raises(RuntimeError,match='changed'):
            verify_deterministic_diagnostic()
    finally:
        torch.use_deterministic_algorithms(old,warn_only=old_warn)


def test_rejects_unsupported_modes(settings, monkeypatch):
    monkeypatch.setenv('QWEN35_DETERMINISTIC_DIAG','1')
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    for invalid in (replace(settings,train=replace(settings.train,fp8='e4m3')),
                    replace(settings,train=replace(settings.train,optimizer_cpu_offload=True))):
        with pytest.raises(ValueError,match='restricted'):
            configure_deterministic_diagnostic(invalid)
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    with pytest.raises(RuntimeError,match='before CUDA initialization'):
        configure_deterministic_diagnostic(settings)
    monkeypatch.setenv('QWEN35_DETERMINISTIC_DIAG','0')
    with pytest.raises(ValueError,match='unset or exactly 1'):
        configure_deterministic_diagnostic(settings)


def test_causal_conv_mode_requires_fixed_env_and_global_off(settings, monkeypatch):
    old = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        monkeypatch.delenv('QWEN35_DETERMINISTIC_DIAG', raising=False)
        monkeypatch.setenv('QWEN35_CONV_DETERMINISTIC_DIAG', '1')
        monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
        monkeypatch.delenv('CAUSAL_CONV1D_DETERMINISTIC', raising=False)
        with pytest.raises(RuntimeError, match='settings changed'):
            configure_deterministic_diagnostic(settings)
        monkeypatch.setenv('CAUSAL_CONV1D_DETERMINISTIC', '1')
        assert configure_deterministic_diagnostic(settings) is True
        assert not torch.are_deterministic_algorithms_enabled()
        verify_deterministic_diagnostic()
        monkeypatch.setenv('CAUSAL_CONV1D_DETERMINISTIC', '0')
        with pytest.raises(RuntimeError, match='settings changed'):
            verify_deterministic_diagnostic()
        monkeypatch.setenv('CAUSAL_CONV1D_DETERMINISTIC', '1')
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match='settings changed'):
            verify_deterministic_diagnostic()
        monkeypatch.setenv('QWEN35_DETERMINISTIC_DIAG', '1')
        with pytest.raises(ValueError, match='cannot be combined'):
            configure_deterministic_diagnostic(settings)
    finally:
        torch.use_deterministic_algorithms(old, warn_only=old_warn)
