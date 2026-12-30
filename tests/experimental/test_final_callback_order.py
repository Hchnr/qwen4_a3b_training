"""Validate final hook ordering against the pinned Megatron CallbackManager."""
import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest

from qwen_sft.megatron.flash_next.exit_gate import FinalCallback
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from qwen_sft.megatron.flash_next.mfu_window import WindowCallbacks, install_window_callbacks


@pytest.fixture
def manager_class(monkeypatch):
    for name in ('megatron', 'megatron.training'):
        module = types.ModuleType(name); module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    name = 'megatron.training.callbacks'
    spec = importlib.util.spec_from_file_location(name, os.environ['PINNED_CALLBACKS'])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module.CallbackManager, module.Callback


def setup(tmp_path, manager_class, enabled):
    manager_type, base = manager_class
    class Action(base):
        memory_diagnostic = True
        flash_mfu_interval = 1
        enable_final_gate = enabled
        out = tmp_path
        def on_train_step_start(self, context): pass
        def on_train_step_end(self, context): pass
        def on_train_end(self, context): pass
    action = Action()
    win = WindowCallbacks(action, first=6, last=55, out=tmp_path, session='fixture', diagnostic_stop_step=60)
    manager = install_window_callbacks(action, win, manager_type)
    final = FinalCallback(callback=action, run_id='a'*32, stop_step=60, output=tmp_path)
    if enabled: manager.register('on_train_end', final.after_train)
    settings = types.SimpleNamespace(model=types.SimpleNamespace(is_flash_next=True, freeze_ngram_embeddings=True),
        parallel=types.SimpleNamespace(megatron_fsdp=True),
        train=types.SimpleNamespace(optimizer_cpu_offload=True, cpu_optimizer_bucket_bytes=1024,
                                    flash_streaming_dcp=False))
    config = types.SimpleNamespace(checkpoint=types.SimpleNamespace(), train=types.SimpleNamespace(exit_interval=60),
                                   data=types.SimpleNamespace(dataset=types.SimpleNamespace(settings=settings)))
    return MemoryDiagnostic(tmp_path, tmp_path, tmp_path, 60, local_output=True), config, manager, final


def test_disabled_manager_unchanged(tmp_path, manager_class, monkeypatch):
    monkeypatch.delenv('QWEN_FLASH_FINAL_GATE_RUN_ID', raising=False)
    policy, config, manager, _ = setup(tmp_path, manager_class, False)
    policy.validate_runtime(config, manager)


def test_final_gate_last_and_identity_bound(tmp_path, manager_class, monkeypatch):
    monkeypatch.setenv('QWEN_FLASH_FINAL_GATE_RUN_ID', 'a'*32)
    policy, config, manager, final = setup(tmp_path, manager_class, True)
    policy.validate_runtime(config, manager)
    final.run_id = 'b'*32
    with pytest.raises(ValueError, match='identity'):
        policy.validate_runtime(config, manager)
    final.run_id = 'a'*32
    manager.register('on_train_end', lambda _: None)
    with pytest.raises(ValueError):
        policy.validate_runtime(config, manager)


def test_gate_cannot_be_installed_without_opt_in(tmp_path, manager_class, monkeypatch):
    monkeypatch.delenv('QWEN_FLASH_FINAL_GATE_RUN_ID', raising=False)
    policy, config, manager, _ = setup(tmp_path, manager_class, True)
    with pytest.raises(ValueError, match='explicit opt-in'):
        policy.validate_runtime(config, manager)
