"""Run the native masked-loss checks after forward/backward, before parameter updates."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar


_active = ContextVar("action58_masked_loss_validations", default=None)


def capture_masked_loss_validation():
    active = _active.get()
    if active is None:
        return nullcontext()
    rerun, keys = active
    key = f"action58-masked-loss-{len(keys)}"
    keys.append(key)
    return rerun.capture_deferred_validations(key)


class MaskedLossValidation:
    @contextmanager
    def observe_forward_backward(self, *, model, iteration, pg_collection):
        from megatron.core.rerun_state_machine import RerunMode, get_rerun_state_machine

        rerun = get_rerun_state_machine()
        if rerun.get_mode() != RerunMode.DISABLED:
            # Other modes identify validations by their original call site.
            yield
            return
        keys = []
        token = _active.set((rerun, keys))
        try:
            yield
            for key in keys:
                rerun.run_deferred_validations(key)
        finally:
            for key in keys:
                rerun.clear_deferred_validations(key)
            _active.reset(token)

    def __call__(self, *, model, optimizer, iteration, pg_collection):
        # Megatron also invokes observers immediately before the optimizer.
        # Checks already ran inside the forward/backward context, before
        # Megatron decides whether the update can proceed.
        pass
