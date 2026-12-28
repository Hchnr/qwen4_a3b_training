"""Fail-closed CPU contracts for a future vision forward-only graph gate.

This is not a CUDA-graph backend, not a production model patch, and the
guards here are necessary rather than sufficient for TE/FSDP correctness.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class THDKey:
    device: str
    dtype: torch.dtype
    hidden: int
    offsets: tuple[int, ...]
    max_seqlen: int
    rope_shape: tuple[int, ...]
    layer_start: int
    layer_count: int


def thd_key(*, device, dtype, hidden, offsets, max_seqlen, rope_shape, layer_start, layer_count):
    if dtype is not torch.bfloat16 or type(hidden) is not int or hidden <= 0:
        raise ValueError("expected positive BF16 vision hidden dimension")
    if type(offsets) is not tuple or len(offsets) < 2 or any(type(x) is not int for x in offsets):
        raise ValueError("THD offsets must be a nonempty immutable integer tuple")
    if offsets[0] != 0 or any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("THD offsets must start at zero and strictly increase")
    if type(max_seqlen) is not int or max_seqlen != max(b - a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("THD max_seqlen must equal the longest actual frame")
    if type(rope_shape) is not tuple or len(rope_shape) < 1 or rope_shape[0] != offsets[-1]:
        raise ValueError("RoPE must describe every patch without truncation")
    if type(layer_start) is not int or layer_start < 0 or layer_count not in (1, 3):
        raise ValueError("P0 supports exactly one or three adjacent layers")
    return THDKey(str(device), dtype, hidden, offsets, max_seqlen, rope_shape, layer_start, layer_count)


def _plain(value):
    if type(value) not in (torch.Tensor, torch.nn.Parameter) or value.layout != torch.strided:
        raise ValueError("only ordinary strided tensors are eligible")
    return value


def reject_aliases(*tensors):
    tensors = tuple(map(_plain, tensors))
    for index, left in enumerate(tensors):
        for right in tensors[index + 1:]:
            if torch._C._is_alias_of(left, right):
                raise ValueError("input, metadata and output buffers must have independent storage")


class ParameterLease:
    """Hold tensor/storage references and detect mutation, replacement or rebinding.

    Passing this guard does not prove FSDP ownership or absence of hidden TE
    mutations; those remain explicit blockers for the real backend.
    """

    def __init__(self, named):
        self.original = dict(named)
        if not self.original:
            raise ValueError("empty parameter set")
        self.snapshots = {name: self._snapshot(value) for name, value in self.original.items()}
        self.storages = tuple(value.untyped_storage() for value in self.original.values())

    @staticmethod
    def _snapshot(tensor):
        tensor = _plain(tensor)
        return (id(tensor), tensor.untyped_storage()._cdata, tensor.data_ptr(), tensor._version,
                tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(), tensor.dtype, tensor.device)

    def verify(self, named):
        current = dict(named)
        if current.keys() != self.original.keys():
            raise RuntimeError("parameter set changed during the lease")
        if any(self._snapshot(current[name]) != snapshot for name, snapshot in self.snapshots.items()):
            raise RuntimeError("parameter identity, storage, version or layout changed during the lease")


class SlotLease:
    """One microbatch-owned slot; release requires its backward and events."""

    def __init__(self, slot):
        if type(slot) is not int or not 0 <= slot < 4:
            raise ValueError("GA4 requires slot 0..3")
        self.slot = slot
        self.active = False

    def acquire(self):
        if self.active:
            raise RuntimeError("slot still owns a live microbatch")
        self.active = True

    def release_after_backward(self, *, backward_returned, stream_events):
        if not self.active or backward_returned is not True or not stream_events:
            raise RuntimeError("backward and all participating stream events are required")
        if not all(event.query() for event in stream_events):
            raise RuntimeError("slot stream work is not complete")
        self.active = False


def require_real_te_fsdp_proof():
    """Never promote CPU contracts to a claim about opaque TE/FSDP state."""
    raise RuntimeError(
        "TE/FSDP CUDA capture is disabled: opaque TE side effects, stream ownership, "
        "and the FSDP unsharded-storage lease have not been proved"
    )
