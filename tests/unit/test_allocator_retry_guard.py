import importlib.util
from pathlib import Path

import pytest
import torch

from qwen_sft.megatron import allocator_retry_guard as guard


def test_allocator_guard_rejects_alias_wrong_backend_or_mutation(monkeypatch):
    monkeypatch.delenv('QWEN35_ALLOC_PERF_DIAG', raising=False)
    assert guard.configure() is False
    monkeypatch.setenv('QWEN35_ALLOC_PERF_DIAG', '1')
    monkeypatch.setenv('PYTORCH_ALLOC_CONF', guard._BASE)
    monkeypatch.delenv('PYTORCH_CUDA_ALLOC_CONF', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(torch.cuda, 'get_allocator_backend', lambda: 'native')
    monkeypatch.setattr(torch._C, '_accelerator_getAllocatorSettings', lambda: guard._BASE)
    assert guard.configure() is True
    guard.verify()
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', 'backend:cudaMallocAsync')
    with pytest.raises(RuntimeError, match='changed'):
        guard.verify()
    with pytest.raises(RuntimeError, match='alias'):
        guard.configure()
    monkeypatch.delenv('PYTORCH_CUDA_ALLOC_CONF')
    monkeypatch.setattr(torch.cuda, 'get_allocator_backend', lambda: 'cudaMallocAsync')
    with pytest.raises(RuntimeError, match='native'):
        guard.configure()
    monkeypatch.setattr(torch.cuda, 'get_allocator_backend', lambda: 'native')
    monkeypatch.setattr(torch._C, '_accelerator_getAllocatorSettings', lambda: 'different')
    with pytest.raises(RuntimeError, match='parsed unexpected'):
        guard.configure()
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    with pytest.raises(RuntimeError, match='before CUDA initialization'):
        guard.configure()


def test_comparator_rejects_input_and_software_mismatch():
    path=Path(__file__).resolve().parents[2]/'tools/allocator_retry/compare_pair.py'
    spec=importlib.util.spec_from_file_location('allocator_retry_pair', path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base={name: 'same' for name in mod.FIELDS}
    base.update(train_iters=24,timed_steps=list(range(5,25)),skipped=0,nonfinite=0,native_updates=24,
                useful={'useful_mfu_percent':45.0,'timed_seconds_sum':140.0},label='x',per_rank_memory={})
    assert mod.compare(base,base)['time_cost_pct']==0
    for field in ('input_fp_sha256','code_sha256','config_settings','initial_probes'):
        other=base.copy(); other[field]='mismatch'
        with pytest.raises(ValueError,match='pair mismatch'):
            mod.compare(base,other)
