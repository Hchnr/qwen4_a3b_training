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
