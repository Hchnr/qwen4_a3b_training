"""Opt-in head recompute flag; trainer enforces the no-save diagnostic guard."""
import os

def head_recompute_enabled(environ=None):
    value = (os.environ if environ is None else environ).get('QWEN_FLASH_HEAD_RECOMPUTE', '0')
    if value not in ('0', '1'):
        raise ValueError('QWEN_FLASH_HEAD_RECOMPUTE must be 0 or 1')
    return value == '1'
