"""Read-only structural audit of native torch_dist tensor chunks."""

import math
from pathlib import Path


def audit_torch_dist_storage(checkpoint):
    """Require valid storage ranges and an exact, disjoint cover of every tensor.

    This validates metadata and file extents; payload bytes are checked
    separately against HF in a new process. The input is a trusted local
    torch_dist checkpoint, whose metadata PyTorch deserializes.
    """
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    root = Path(checkpoint).resolve(strict=True)
    metadata = FileSystemReader(root).read_metadata()
    storage = {}
    for index, info in metadata.storage_data.items():
        path = (root / info.relative_path).resolve(strict=True)
        if (not path.is_relative_to(root) or not path.is_file() or info.offset < 0 or info.length <= 0
                or info.offset + info.length > path.stat().st_size):
            raise ValueError(f'invalid checkpoint storage extent for {index}')
        if index.offset is not None:
            key = (index.fqn, tuple(index.offset))
            if key in storage:
                raise ValueError(f'duplicate checkpoint storage chunk {key}')
            storage[key] = str(path.relative_to(root))
    tensors = chunks = 0
    for name, item in metadata.state_dict_metadata.items():
        if not isinstance(item, TensorStorageMetadata):
            continue
        tensors += 1
        shape = tuple(item.size)
        pieces = [(tuple(chunk.offsets), tuple(chunk.sizes)) for chunk in item.chunks]
        chunks += len(pieces)
        if len({offset for offset, _ in pieces}) != len(pieces):
            raise ValueError(f'duplicate checkpoint tensor chunk: {name}')
        if sum(math.prod(size) for _, size in pieces) != math.prod(shape):
            raise ValueError(f'checkpoint tensor chunks do not cover: {name}')
        active = []
        for offset, size in sorted(pieces):
            if (len(offset) != len(shape) or len(size) != len(shape)
                    or any(o < 0 or s < 0 or o + s > d for o, s, d in zip(offset, size, shape))
                    or (name, offset) not in storage):
                raise ValueError(f'checkpoint tensor chunk is out of bounds or missing: {name}')
            if not shape:
                if active:
                    raise ValueError(f'overlapping scalar chunks: {name}')
                active.append((offset, size))
                continue
            active = [(old, old_size) for old, old_size in active if old[0] + old_size[0] > offset[0]]
            if any(all(max(a, b) < min(a + sa, b + sb)
                       for a, sa, b, sb in zip(offset, size, old, old_size)) for old, old_size in active):
                raise ValueError(f'overlapping checkpoint tensor chunks: {name}')
            active.append((offset, size))
    if not tensors or not chunks:
        raise ValueError('checkpoint contains no tensor chunks')
    return {'tensor_entries': tensors, 'tensor_chunks': chunks, 'storage_entries': len(metadata.storage_data),
            'storage_files': sorted(set(storage.values()))}
