"""The extended audit must never infer a permissive GA for an unknown pack."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "tools" / "audit_fixed_longer.py"
spec = importlib.util.spec_from_file_location("longer_audit", PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize("budget,ga", [(16128, 4), (24576, 3), (32256, 2)])
def test_expected_real_ga_only(budget, ga):
    assert audit.validated_longer_ga(budget, ga) == ga


@pytest.mark.parametrize("budget,ga", [(16128, 3), (24576, 2), (32256, 3), (32768, 2)])
def test_reject_wrong_or_unknown_geometry(budget, ga):
    with pytest.raises(ValueError, match="Unexpected long-pack"):
        audit.validated_longer_ga(budget, ga)


@pytest.mark.parametrize("steps,warmup", [(8, 1), (8, 4), (24, 4)])
def test_supported_timing_windows(steps, warmup):
    audit.validate_window(steps, warmup)


@pytest.mark.parametrize("steps,warmup", [(8, 2), (24, 1), (4, 1)])
def test_reject_unexpected_timing_window(steps, warmup):
    with pytest.raises(ValueError, match="Unexpected timing window"):
        audit.validate_window(steps, warmup)


def test_paired_uses_physical_ga2_and_four_original_packs():
    assert audit.validated_longer_ga(16128, 2, paired=True) == 4
    with pytest.raises(ValueError):
        audit.validated_longer_ga(16128, 4, paired=True)
    with pytest.raises(ValueError):
        audit.validated_longer_ga(32256, 2, paired=True)


def test_paired_and_explicit_current_analyzers_load_from_checkout(monkeypatch):
    current = PATH.parent / 'compare_performance.py'
    assert Path(audit.load_performance_analyzer(True).__file__).resolve() == current
    assert Path(audit.load_performance_analyzer(False, current=True).__file__).resolve() == current


def test_pack_fingerprint_accepts_only_optional_logical_lengths_missing():
    fields=('input_ids_hash','segment_lengths','logical_segment_lengths')
    raw={'input_ids_hash':'abc','segment_lengths':[3,4]}
    assert audit.pack_fingerprint(raw, fields) == audit.pack_fingerprint({**raw,'logical_segment_lengths':None},fields)
    assert audit.pack_fingerprint(raw, fields) != audit.pack_fingerprint({**raw,'logical_segment_lengths':[3,4]},fields)
    with pytest.raises(KeyError):
        audit.pack_fingerprint({'segment_lengths':[3,4]}, fields)
