"""Fail-closed state for a local-output, same-source QSA diagnostic."""
import os

_MODE = None
_WORLD_VERIFIED = False
# The synthetic CPU bitwise gate is known to fail. Do not make this an
# environment option: a future change must resolve and revalidate the gate.
_TRAINING_GATE_PASSED = False


def shared_teacher_enabled():
    global _MODE
    value = os.environ.get('QWEN_FLASH_QSA_SHARED_TEACHER', '0')
    if value not in ('0', '1'):
        raise ValueError('QWEN_FLASH_QSA_SHARED_TEACHER must be 0 or 1')
    enabled = value == '1'
    if _MODE is None:
        _MODE = enabled
    elif _MODE != enabled:
        raise RuntimeError('QSA shared teacher mode cannot change within a process')
    return enabled


def mark_verified(snapshot):
    """Call only after WORLD has accepted the full local diagnostic snapshot."""
    global _WORLD_VERIFIED
    enabled = shared_teacher_enabled()
    if snapshot.get('qsa_shared_teacher', False) is not enabled:
        raise RuntimeError('QSA shared teacher mode does not match WORLD snapshot')
    _WORLD_VERIFIED = True


def mode_after_world_preflight(*, is_dense):
    if type(is_dense) is not bool:
        raise ValueError('is_dense must be bool')
    enabled = shared_teacher_enabled()
    if enabled and not _WORLD_VERIFIED:
        raise RuntimeError('QSA shared teacher requires successful WORLD diagnostic preflight')
    if enabled and is_dense and not _TRAINING_GATE_PASSED:
        raise RuntimeError('QSA shared teacher training blocked: CPU strict bitwise gate failed')
    return enabled and is_dense
