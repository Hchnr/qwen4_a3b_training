"""Opt-in installer for the b759 token boundary; not a training launcher.

External WORLD admission, no-save policy, source identity, device locks and
failure handling must be integrated before this can be used for training.
"""
import functools


def install(training, finalizer_module, boundary, isolated_function):
    if not all(callable(value) for value in
               (training.train_step, training.finalize_model_grads, boundary, isolated_function)):
        raise ValueError('missing pinned finalizer or training hooks')
    original_finalizer = training.finalize_model_grads
    original_step = training.train_step
    if getattr(original_step, '_flash_b759_token_boundary', False):
        raise RuntimeError('token-boundary hook already installed')
    candidate = isolated_function(finalizer_module, boundary)
    @functools.wraps(original_step)
    def checked_step(*args, **kwargs):
        config = kwargs.get('config') if 'config' in kwargs else (args[5] if len(args) > 5 else None)
        if getattr(config, 'finalize_model_grads_func', None) is not candidate:
            raise RuntimeError('token-boundary finalizer is not bound to training config')
        return original_step(*args, **kwargs)
    checked_step._flash_b759_token_boundary = True
    training.finalize_model_grads = candidate
    try:
        training.train_step = checked_step
    except BaseException:
        training.finalize_model_grads = original_finalizer
        raise
    def uninstall():
        if training.finalize_model_grads is not candidate or training.train_step is not checked_step:
            raise RuntimeError('token-boundary hooks changed before uninstall')
        training.train_step = original_step
        training.finalize_model_grads = original_finalizer
    return candidate, uninstall
