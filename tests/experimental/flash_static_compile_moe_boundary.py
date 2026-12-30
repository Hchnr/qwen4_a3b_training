"""Test-only eager boundary for Megatron's stream-aware metadata transfer."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def eager_moe_metadata_transfer(dispatcher_module, *, enabled=False):
    """Run the original imported helper eagerly without changing its arguments.

    The caller still selects the CUDA stream, schedules the asynchronous copy,
    records the source tensor on the current stream and synchronizes its event.
    This context changes only Dynamo tracing; it does not own a tensor or a
    stream and is never installed by the production trainer.
    """
    if type(enabled) is not bool:
        raise ValueError('boundary mode must be a boolean')
    original = dispatcher_module.maybe_move_tensor_to_cpu
    if not callable(original):
        raise TypeError('dispatcher metadata-transfer helper must be callable')
    if not enabled:
        yield
        return
    import torch
    with patch.object(dispatcher_module, 'maybe_move_tensor_to_cpu', torch.compiler.disable(original)):
        yield
