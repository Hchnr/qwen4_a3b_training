"""Experimental per-head activation checkpoint for the TP1 CE diagnostic.

Replays the original output projection and native chunked CE in backward.
This is disabled unless explicitly requested and has not been validated with
Megatron FSDP v2. No logits are modified in place or moved to CPU.
"""

import os
from contextlib import contextmanager, nullcontext

import torch
from torch.utils.checkpoint import checkpoint

from .chunked_ce import chunked_native_ce


def configured_head_checkpoint(environ=None):
    value = (os.environ if environ is None else environ).get('QWEN_FLASH_CE_HEAD_CHECKPOINT')
    if value is None:
        return False
    if value != '1':
        raise ValueError('QWEN_FLASH_CE_HEAD_CHECKPOINT must be absent or 1')
    return True


def reject_unverified_training(enabled):
    """Keep the WIP unreachable from training until FSDP version identity is proven."""
    if enabled:
        raise RuntimeError('checkpointed head training is blocked: shared FSDP parameter version identity '
                           'between forward and replay is not yet verified')


def _description(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError('checkpoint head observation must be a tensor')
    return {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
            'requires_grad': tensor.requires_grad}


def _megatron_checkpoint_contexts():
    # Fail closed if the pinned MCore replay helpers are absent.  A replay is
    # not another logical forward for MCore's tensor observers.
    from megatron.core.activation_policy.recompute.checkpointing import activation_recompute_context
    from megatron.core.tensor_observation import suspend_tensor_observations

    @contextmanager
    def recompute():
        with activation_recompute_context(), suspend_tensor_observations():
            yield
    return nullcontext(), recompute()


def _megatron_recompute_marker():
    from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing
    return bool(is_activation_recomputing())


def checkpoint_native_head(language, hidden, labels, chunk_rows, *, project_logits, context_fn=None,
                           marker_fn=None):
    """Return loss and *actual* forward/recomputation tensor metadata.

    Events contain no tensor references.  The shared output module is called
    through ``project_logits`` once in forward and again in backward.  Both
    calls must participate in the pinned FSDP execution schedule; CPU tests
    alone do not establish that distributed invariant.
    """
    if torch.compiler.is_compiling():
        raise RuntimeError('checkpointed head has not been validated with torch.compile')
    if (not torch.is_grad_enabled() or not hidden.requires_grad
            or not isinstance(labels, torch.Tensor) or not callable(project_logits)):
        raise ValueError('checkpointed head requires grad-enabled hidden states and a projection')
    if context_fn is None:
        context_fn = _megatron_checkpoint_contexts
        marker_fn = _megatron_recompute_marker if marker_fn is None else marker_fn
    events = []

    def run(tensor, target):
        logits = project_logits(language, tensor, None, None)
        events.append({'phase': 'forward' if not events else 'recompute',
                       'hidden': _description(tensor), 'logits': _description(logits),
                       'grad_enabled': torch.is_grad_enabled(),
                       'mcore_recompute': None if marker_fn is None else marker_fn()})
        return chunked_native_ce(language, target, logits, chunk_rows)

    # Non-reentrant checkpoint retains a true autograd graph in the first
    # forward.  No tensor mutation or .data access is used.
    # Labels are an explicit checkpoint input so PyTorch version-checks them
    # before replay; capturing mutable labels only in a closure would silently
    # replay with a changed target.
    loss = checkpoint(run, hidden, labels, use_reentrant=False, preserve_rng_state=True,
                      context_fn=context_fn)
    return loss, events
