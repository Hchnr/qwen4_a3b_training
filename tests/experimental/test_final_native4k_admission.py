"""Regression tests for strict real-audit source identity; CPU only."""
import importlib.util
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path('/tmp/flash-native4k-ce64-f683-final/node0/audit')
ORIGINAL = Path('/tmp/flash-native4k-ce64-f683-final/node0/snapshot/native4k_admission.py')
AUDIT_SHA = '8e47297279548004d775dcaad133740491a52b47d3884fb02caeff148fcf6a75'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs(tmp_path):
    if not AUDIT.is_dir() or not ORIGINAL.is_file(): pytest.skip('original local 4K audit unavailable')
    for name in ('configs', 'src'):
        shutil.copytree(ROOT/name, tmp_path/name)
    (tmp_path/'tools/flash_native4k').mkdir(parents=True)
    shutil.copyfile(ROOT/'tools/flash_native4k/audit_data.py', tmp_path/'tools/flash_native4k/audit_data.py')
    return tmp_path


def test_exact_overlay_passes_and_original_gate_rejects(inputs):
    final = load(ROOT/'tools/experimental/diagnostic_supervision/native4k_admission_final.py', 'final_gate')
    original = load(ORIGINAL, 'original_gate')
    final.verify_source(AUDIT, inputs, AUDIT_SHA)
    with pytest.raises(ValueError, match='source file set differs'):
        original.verify_source(AUDIT, inputs, AUDIT_SHA)


@pytest.mark.parametrize('changed', [
    'src/qwen_sft/train.py', 'src/qwen_sft/megatron/callbacks.py',
    'src/qwen_sft/megatron/flash_next/memory_diagnostic.py',
    'src/qwen_sft/megatron/flash_next/mfu_window.py', 'src/qwen_sft/megatron/flash_next/exit_gate.py',
    'src/qwen_sft/megatron/flash_next/chunked_ce.py',
    'configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml',
])
def test_mutated_source_or_config_fails_closed(inputs, changed):
    final = load(ROOT/'tools/experimental/diagnostic_supervision/native4k_admission_final.py', 'final_gate')
    with (inputs/changed).open('a') as out: out.write('\n# unexpected change\n')
    with pytest.raises(ValueError): final.verify_source(AUDIT, inputs, AUDIT_SHA)


def test_extra_python_or_wrong_audit_hash_fails(inputs):
    final = load(ROOT/'tools/experimental/diagnostic_supervision/native4k_admission_final.py', 'final_gate')
    (inputs/'src/qwen_sft/unexpected.py').write_text('')
    with pytest.raises(ValueError, match='source file set differs'):
        final.verify_source(AUDIT, inputs, AUDIT_SHA)
    with pytest.raises(ValueError): final.verify_source(AUDIT, inputs, '0'*64)
