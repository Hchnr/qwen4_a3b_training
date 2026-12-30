"""Read-only structural audit of native torch_dist tensor chunks."""

import math
from pathlib import Path
import stat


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
    files = {}
    for index, info in metadata.storage_data.items():
        relative = info.relative_path
        if relative not in files:
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f'invalid checkpoint storage file for {index}')
            file_stat = path.stat()
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError(f'invalid checkpoint storage file for {index}')
            files[relative] = (path, file_stat)
        path, file_stat = files[relative]
        if (info.offset < 0 or info.length <= 0
                or info.offset + info.length > file_stat.st_size):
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
    # Native synchronous save must be complete before audit. Two stat samples
    # per file catch ordinary replacement/truncation while avoiding an NFS
    # lookup for every storage entry. They do not hash payloads or provide an
    # atomic snapshot against concurrent writers or filesystem cache effects.
    for relative, (path, before) in files.items():
        after = path.stat()
        fields = ('st_dev', 'st_ino', 'st_mode', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        if ((root / relative).resolve(strict=True) != path
                or any(getattr(before, field) != getattr(after, field) for field in fields)):
            raise ValueError(f'checkpoint storage file changed during audit: {relative}')
    return {'tensor_entries': tensors, 'tensor_chunks': chunks, 'storage_entries': len(metadata.storage_data),
            'storage_files': sorted(set(storage.values()))}
