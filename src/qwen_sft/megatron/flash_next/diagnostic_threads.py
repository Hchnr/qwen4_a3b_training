"""Strict opt-in intra-op thread identity for local Flash-Next diagnostics."""

import os


def requested_diagnostic_threads(environ=None):
    """Return the requested thread count, or None when the experiment is off."""
    env = os.environ if environ is None else environ
    value = env.get('QWEN_FLASH_DIAGNOSTIC_OMP_THREADS')
    if value is None:
        return None
    if value not in ('2', '8', '16') or env.get('OMP_NUM_THREADS') != value:
        raise ValueError('diagnostic OMP threads must be 2, 8 or 16 and match OMP_NUM_THREADS')
    return int(value)


def verify_actual_threads(requested, torch_module):
    if requested is not None and torch_module.get_num_threads() != requested:
        raise RuntimeError('actual PyTorch intra-op threads differ from the diagnostic request')
