"""Test-process-only QSA switch. No production module or environment switch."""
from contextlib import contextmanager
from functools import wraps


@contextmanager
def inject_qsa_loss(native_module, candidate_loss, *, mode):
    if mode not in ('A', 'B'):
        raise ValueError('mode must be A or B')
    original = native_module.qsa_kl_loss

    @wraps(candidate_loss)
    def call(*args, **kwargs):
        if kwargs.get('dense_implicit') is not True or kwargs.get('selected_block_ids') is not None:
            raise RuntimeError('the test injection only supports actual implicit-dense KL')
        if 'teacher_shared_keys' in kwargs:
            raise RuntimeError('unexpected preexisting shared-teacher switch')
        return candidate_loss(*args, **kwargs, teacher_shared_keys=mode == 'B')

    native_module.qsa_kl_loss = call
    try:
        yield
    finally:
        native_module.qsa_kl_loss = original
