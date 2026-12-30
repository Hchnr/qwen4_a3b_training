"""Errors identify failing code without leaking input samples or exception text."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('weighted_audit', ROOT / 'tools/flash_next_weighted_data_audit.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_sanitized_chained_error_omits_message_and_values():
    try:
        try:
            raise ValueError('SECRET_SAMPLE_CONTENT')
        except ValueError as inner:
            raise RuntimeError('SECRET_PATH') from inner
    except RuntimeError as outer:
        chain = audit._safe_error(outer)
    assert [entry['type'] for entry in chain] == ['RuntimeError', 'ValueError']
    assert chain[0]['frames'][-1]['function'] == 'test_sanitized_chained_error_omits_message_and_values'
    assert 'SECRET' not in json.dumps(chain)
