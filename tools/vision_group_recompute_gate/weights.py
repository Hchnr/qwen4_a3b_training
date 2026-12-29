"""Load one zero-based native Qwen3.5 vision layer from a Megatron torch_dist checkpoint."""

import io
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata


_PREFIX = "vision_model.decoder.layers."
_PARAMETERS = {
    f"{module}.{param}"
    for module in (
        "self_attention.linear_qkv",
        "self_attention.linear_proj",
        "mlp.linear_fc1",
        "mlp.linear_fc2",
    )
    for param in ("weight", "bias")
} | {
    f"{module}.layer_norm_{param}"
    for module in ("self_attention.linear_qkv", "mlp.linear_fc1")
    for param in ("weight", "bias")
}


def load_layer_weights(checkpoint: Path, layer_number: int) -> dict[str, torch.Tensor]:
    """Read only this layer's TP extents, returning the twelve full CPU parameters."""
    checkpoint = Path(checkpoint)
    if not (checkpoint / ".metadata").is_file():
        iteration = int((checkpoint / "latest_checkpointed_iteration.txt").read_text().strip())
        checkpoint = checkpoint / f"iter_{iteration:07d}"
    metadata = FileSystemReader(checkpoint).read_metadata()
    tensors = {
        key.removeprefix(_PREFIX): value
        for key, value in metadata.state_dict_metadata.items()
        if key.startswith(_PREFIX) and isinstance(value, TensorStorageMetadata)
    }
    if tensors.keys() != _PARAMETERS:
        raise ValueError(f"unexpected vision-layer parameter set: {tensors.keys() ^ _PARAMETERS}")

    result = {}
    for name, tensor_meta in tensors.items():
        if not 0 <= layer_number < tensor_meta.size[0]:
            raise IndexError(f"vision layer {layer_number} outside [0, {tensor_meta.size[0]})")
        weight = torch.empty(tensor_meta.size[1:], dtype=tensor_meta.properties.dtype, device="cpu")
        covered = torch.zeros_like(weight, dtype=torch.bool)
        for chunk in tensor_meta.chunks:
            if chunk.offsets[0] != layer_number:
                continue
            if chunk.sizes[0] != 1:
                raise ValueError(f"expected checkpoint extents split by layer for {name}")
            index = MetadataIndex(_PREFIX + name, chunk.offsets)
            storage = metadata.storage_data[index]
            with (checkpoint / storage.relative_path).open("rb") as handle:
                handle.seek(storage.offset)
                payload = handle.read(storage.length)
            part = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
            if part.shape != chunk.sizes or part.dtype != weight.dtype:
                raise ValueError(f"checkpoint payload disagrees with metadata for {index}")
            region = tuple(slice(start, start + size) for start, size in zip(chunk.offsets[1:], chunk.sizes[1:]))
            if covered[region].any() or weight[region].shape != part.shape[1:]:
                raise ValueError(f"overlap or invalid extent for {index}")
            weight[region].copy_(part[0])
            covered[region].fill_(True)
        if not covered.all():
            raise ValueError(f"incomplete checkpoint for layer {layer_number} parameter {name}")
        result[name] = weight
    return result


def load_other_weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    """Read every non-decoder vision tensor from its exact DCP extents."""
    checkpoint = Path(checkpoint)
    if not (checkpoint / ".metadata").is_file():
        iteration = int((checkpoint / "latest_checkpointed_iteration.txt").read_text().strip())
        checkpoint = checkpoint / f"iter_{iteration:07d}"
    metadata = FileSystemReader(checkpoint).read_metadata()
    result = {}
    prefix = "vision_model."
    for key, tensor_meta in metadata.state_dict_metadata.items():
        if not key.startswith(prefix) or key.startswith(_PREFIX) or not isinstance(tensor_meta, TensorStorageMetadata):
            continue
        full = torch.empty(tensor_meta.size, dtype=tensor_meta.properties.dtype, device="cpu")
        covered = torch.zeros(tensor_meta.size, dtype=torch.bool, device="cpu")
        for chunk in tensor_meta.chunks:
            index = MetadataIndex(key, chunk.offsets)
            storage = metadata.storage_data[index]
            with (checkpoint / storage.relative_path).open("rb") as handle:
                handle.seek(storage.offset)
                part = torch.load(io.BytesIO(handle.read(storage.length)), map_location="cpu", weights_only=True)
            region = tuple(slice(start, start + size) for start, size in zip(chunk.offsets, chunk.sizes, strict=True))
            if part.shape != chunk.sizes or part.dtype != full.dtype or covered[region].any():
                raise ValueError(f"invalid checkpoint extent {index}")
            full[region].copy_(part)
            covered[region].fill_(True)
        if not covered.all():
            raise ValueError(f"incomplete checkpoint tensor {key}")
        result[key.removeprefix(prefix)] = full
    return result
