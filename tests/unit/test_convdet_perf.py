import importlib.util
from pathlib import Path

import pytest
import torch

from qwen_sft.megatron import convdet_perf_guard as guard


def test_guard_is_opt_in_and_rejects_mode_or_global_changes(monkeypatch):
    old = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        monkeypatch.delenv('QWEN35_CONV_PERF_DIAG', raising=False)
        assert guard.configure() is False
        monkeypatch.setenv('QWEN35_CONV_PERF_DIAG', '1')
        monkeypatch.delenv('CAUSAL_CONV1D_DETERMINISTIC', raising=False)
        monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
        assert guard.configure() is True
        guard.verify()
        monkeypatch.setenv('CAUSAL_CONV1D_DETERMINISTIC', '1')
        with pytest.raises(RuntimeError, match='changed'):
            guard.verify()
        assert guard.configure() is True
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match='changed'):
            guard.verify()
        with pytest.raises(RuntimeError, match='global false'):
            guard.configure()
        torch.use_deterministic_algorithms(False)
        monkeypatch.setenv('CAUSAL_CONV1D_DETERMINISTIC', '0')
        with pytest.raises(RuntimeError, match='unset/1'):
            guard.configure()
    finally:
        torch.use_deterministic_algorithms(old, warn_only=old_warn)


def test_comparator_rejects_input_and_software_mismatch():
    path=Path(__file__).resolve().parents[2]/'tools/convdet_perf/compare_pair.py'
    spec=importlib.util.spec_from_file_location('convdet_perf_pair', path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base={name: 'same' for name in mod.FIELDS}
    base.update(train_iters=24,timed_steps=list(range(5,25)),skipped=0,nonfinite=0,native_updates=24,
                useful={'useful_mfu_percent':45.0,'timed_seconds_sum':140.0},label='x',per_rank_memory={})
    assert mod.compare(base,base)['time_cost_pct']==0
    for field in ('input_fp_sha256','code_sha256','config_settings','initial_probes'):
        other=base.copy(); other[field]='mismatch'
        with pytest.raises(ValueError,match='pair mismatch'):
            mod.compare(base,other)
