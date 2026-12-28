"""Fail-closed output isolation for experimental vision Inductor graph partitions.

This code is an experimental correctness gate, not a performance optimization
until a real CUDA multi-microbatch forward/backward test passes.  In particular,
it must never disable the CUDA Graph Tree lifetime checks.
"""

from dataclasses import dataclass
import weakref


@dataclass(frozen=True)
class _Storage:
    device: object
    identity: int
    start: int
    end: int
    tensor_ref: object = None
    metadata: tuple | None = None

    def aliases(self, other):
        if self.device != other.device:
            return False
        return self.identity == other.identity or (
            self.start < other.end and other.start < self.end
        )


def _metadata(tensor):
    # The version check catches ordinary in-place mutation between snapshot and
    # return; Inductor's mutated_input_idxs guard remains independently required.
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(),
            tensor.dtype, tensor.layout, tensor.device, tensor.requires_grad, tensor._version)


def _storage(tensor, *, allow_parameter=False, snapshot_identity=False):
    import torch

    # A subclass may expose synthetic or non-owning storage and needs its own
    # semantics. The exact Parameter class is the only allowed input subclass:
    # it inherits Tensor storage and has disabled __torch_function__ dispatch.
    # Parameter subclasses, DTensor and other custom tensors are still rejected.
    tensor_type = type(tensor)
    if tensor_type is not torch.Tensor and not (allow_parameter and tensor_type is torch.nn.Parameter):
        raise RuntimeError(
            "vision graph partition copy unsupported tensor type "
            f"{tensor_type.__module__}.{tensor_type.__qualname__}"
        )
    if tensor.layout != torch.strided:
        raise RuntimeError(f"vision graph partition copy unsupported tensor layout {tensor.layout}")
    if tensor.device.type not in ("cpu", "cuda"):
        raise RuntimeError("vision graph partition copy requires real CPU/CUDA storage")
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return _Storage(tensor.device, storage._cdata, start, start + storage.nbytes(),
                    weakref.ref(tensor) if snapshot_identity else None,
                    _metadata(tensor) if snapshot_identity else None)


def snapshot_partition_inputs(inputs, constants=()):
    """Record address ranges without retaining inputs that Trees may clear."""
    import torch

    storages = []
    for index, value in enumerate((*inputs, *constants)):
        if isinstance(value, torch.Tensor):
            try:
                storages.append(_storage(value, allow_parameter=True, snapshot_identity=True))
            except RuntimeError as error:
                # Metadata only. Do not print any tensor contents or pointers.
                kind = "input" if index < len(inputs) else "constant"
                location = index if kind == "input" else index - len(inputs)
                raise RuntimeError(f"vision graph partition {kind}[{location}]: {error}") from error
        elif value is not None and not isinstance(value, (int, torch.SymInt)):
            # The pinned ABI contains tensors, integer/symbolic sizes and None.
            # In particular, do not skip a nested container hiding a tensor.
            raise RuntimeError("unsupported vision graph partition input")
    return tuple(storages)


def isolate_partition_outputs(outputs, input_storages):
    """Copy fresh outputs; reject cases where copying could alter alias semantics.

    The pinned boxed Inductor ABI can return a tuple during warmup and a list
    during graph replay, containing tensors, ints, and None. Preserve the
    exact built-in container type; reject container subclasses and nesting.
    One output may pass through unchanged only if it is exactly one original
    input Tensor object with unchanged metadata/version. Weak references do not
    extend its lifetime; the native graph-overwrite check remains responsible
    for any graph-managed input. Views, multiple aliases, tensor subclasses and
    overlapping outputs still fail closed.
    """
    import torch

    if type(outputs) not in (list, tuple):
        raise RuntimeError(f"unexpected vision graph partition output container: {type(outputs).__qualname__}")
    storages = []
    copy_output = []
    for value in outputs:
        if value is None or type(value) is int:
            copy_output.append(False)
            continue
        if type(value) is not torch.Tensor:
            raise RuntimeError("unsupported vision graph partition output")
        if value.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("vision graph partition output cannot be copied during capture")
        if value.is_conj() or value.is_neg() or torch._debug_has_internal_overlap(value) != 0:
            raise RuntimeError("unsupported vision graph partition output view")
        info = _storage(value)
        if any(info.aliases(previous) for previous in storages):
            raise RuntimeError("aliased vision graph partition outputs require explicit semantics")
        aliases = [previous for previous in input_storages if info.aliases(previous)]
        if aliases:
            if (len(aliases) != 1 or aliases[0].tensor_ref is None
                    or aliases[0].tensor_ref() is not value or aliases[0].metadata != _metadata(value)):
                raise RuntimeError("aliased vision graph partition output requires unchanged input identity and metadata")
            copy_output.append(False)
        else:
            copy_output.append(True)
        storages.append(info)

    copies = []
    for value, should_copy in zip(outputs, copy_output, strict=True):
        if not should_copy:
            copies.append(value)
            continue
        # empty_strided alone drops storage_offset. Preserve the exact shape,
        # stride and offset, but fail rather than allocate an unbounded prefix.
        offset = value.storage_offset()
        if offset > max(value.numel(), 1024):
            raise RuntimeError("vision graph output storage offset is too large to isolate")
        span = 0 if value.numel() == 0 else 1 + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride()))
        base = torch.empty(offset + span, device=value.device, dtype=value.dtype)
        copy = torch.as_strided(base, value.shape, value.stride(), offset)
        copy.copy_(value)
        copies.append(copy)
    return tuple(copies) if type(outputs) is tuple else copies
