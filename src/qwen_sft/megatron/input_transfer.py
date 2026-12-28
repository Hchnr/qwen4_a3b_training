"""Reuse read-only device inputs of repeated fixed Action58 microbatches."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from weakref import ref

import torch

from .vision_grid import attach_host_vision_grid


@dataclass
class _Entry:
    source: ref
    source_versions: tuple
    batch: object
    device_versions: tuple


def _versions(tensors):
    return tuple(t._version for t in tensors)


class FixedBatchTransfer:
    # Rank 6 alternates between two packs. Each individual 16K pack fits in 84 MiB.
    # At most two 128-MiB entries per process; larger packs use the original path.
    max_entries = 2
    max_entry_bytes = 128 * 1024**2

    def __init__(self, *, host_vision_grid=False):
        self.host_vision_grid = host_vision_grid
        self.entries = OrderedDict()
        self.hits = self.uploads = self.bypasses = 0

    def prepare(self, batch, device):
        device = torch.device(device)
        tensors = batch.as_dict()
        if (device.type not in ("cpu", "cuda") or torch.is_inference_mode_enabled()
                or any(t.device.type != "cpu" or t.requires_grad or t.is_inference() for t in tensors.values())):
            self.bypasses += 1
            return None

        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        key = (id(batch), device, stream.cuda_stream if stream is not None else None)
        versions = _versions(tensors.values())
        entry = self.entries.pop(key, None)
        if (entry is not None and entry.source() is batch and entry.source_versions == versions
                and entry.device_versions == _versions(entry.batch.as_dict().values())):
            self.entries[key] = entry
            self.hits += 1
            return entry.batch
        del entry

        size = sum(t.numel() * (2 if name == "pixel_values" else t.element_size()) for name, t in tensors.items())
        if size > self.max_entry_bytes:
            self.bypasses += 1
            return None
        if len(self.entries) >= self.max_entries:
            self.entries.popitem(last=False)

        uploaded = {}
        for name, source in tensors.items():
            dtype = torch.bfloat16 if name == "pixel_values" else source.dtype
            if stream is None:
                uploaded[name] = source.to(device=device, dtype=dtype, copy=True)
                continue
            # Convert before H2D: transfer exactly the BF16 bytes used by the native
            # pixel projection. The pinned allocator tracks the asynchronous copy.
            staged = torch.empty_like(source, dtype=dtype, device="cpu", pin_memory=True)
            staged.copy_(source)
            uploaded[name] = staged.to(device, non_blocking=True)
        if self.host_vision_grid:
            attach_host_vision_grid(batch.image_grid_thw, uploaded["image_grid_thw"])

        prepared = replace(batch, **uploaded)
        self.entries[key] = _Entry(ref(batch), versions, prepared, _versions(uploaded.values()))
        self.uploads += 1
        return prepared
