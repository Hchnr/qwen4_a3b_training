"""Read the local rows of a split Flash-Next PLE table in bounded chunks.

This reader does not construct a Megatron model or launch collectives. It
checks safetensors headers first, then reads only row slices that intersect
its requested interval. The caller determines the actual WORLD/EP owner and
keeps the output storage alive through Bridge import.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from qwen_sft.assets import inspect_weights


PLE_PREFIX = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_'


@dataclass(frozen=True)
class PLERowChunk:
    global_start: int
    local_start: int
    shard_index: int
    shard_start: int
    values: torch.Tensor


class PLEShardReader:
    """Access numerically ordered PLE shards in a local safetensors snapshot.

    Defaults describe the pinned 180B snapshot. Alternate dimensions are
    explicit to support small test snapshots. The last shard may be shorter
    than the others. Integer indices are Python integers, including offsets
    whose flattened element index exceeds signed 32-bit limits.
    """

    def __init__(self, root, *, prefix=PLE_PREFIX, num_shards=128,
                 shard_rows=2_500_012, width=160):
        if not isinstance(prefix, str) or not prefix:
            raise ValueError('prefix must be a nonempty string')
        if any(type(n) is not int or n < 1 for n in (num_shards, shard_rows, width)):
            raise ValueError('num_shards, shard_rows and width must be positive integers')
        self.root = Path(root).resolve(strict=True)
        self.prefix = prefix
        self.num_shards, self.shard_rows, self.width = num_shards, shard_rows, width
        records = inspect_weights(self.root)
        expected = [f'{prefix}{i}.weight' for i in range(num_shards)]
        actual = {key for key in records if key.startswith(prefix)}
        if actual != set(expected):
            raise ValueError('PLE shard keys differ from the expected numeric sequence')
        self.records = tuple(records[key] for key in expected)
        for i, record in enumerate(self.records):
            if (record.dtype != 'BF16' or len(record.shape) != 2 or record.shape[1] != width
                    or record.shape[0] < 1 or record.shape[0] > shard_rows
                    or (i < num_shards - 1 and record.shape[0] != shard_rows)):
                raise ValueError(f'Unexpected PLE shape or dtype for shard {i}')
        self.total_rows = (num_shards - 1) * shard_rows + self.records[-1].shape[0]

    def owner_range(self, rank, world_size):
        """Return the contiguous global row interval owned by ``rank``."""
        if type(world_size) is not int or world_size < 1 or type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError('rank and world_size must describe a valid owner')
        if self.total_rows % world_size:
            raise ValueError('PLE row count must divide evenly among owners')
        local_rows = self.total_rows // world_size
        return rank * local_rows, (rank + 1) * local_rows

    def iter_range(self, start, end, *, chunk_rows=65_536):
        """Yield chunks in ``[start, end)`` without loading nonintersecting rows."""
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end <= self.total_rows
                or type(chunk_rows) is not int or chunk_rows < 1):
            raise ValueError('invalid PLE row range or chunk size')
        if start == end:
            return
        first, last = start // self.shard_rows, (end - 1) // self.shard_rows
        for shard in range(first, last + 1):
            shard_global = shard * self.shard_rows
            lo = max(start, shard_global) - shard_global
            hi = min(end, shard_global + self.records[shard].shape[0]) - shard_global
            key = f'{self.prefix}{shard}.weight'
            with safe_open(str(self.root / self.records[shard].shard), framework='pt', device='cpu') as f:
                view = f.get_slice(key)
                for offset in range(lo, hi, chunk_rows):
                    stop = min(offset + chunk_rows, hi)
                    absolute = shard_global + offset
                    values = view[offset:stop, :]
                    if values.dtype != torch.bfloat16 or values.shape != (stop - offset, self.width):
                        raise ValueError(f'Unexpected PLE slice for shard {shard}')
                    yield PLERowChunk(absolute, absolute - start, shard, offset, values)

    def iter_owner_chunks(self, rank, world_size, *, chunk_rows=65_536):
        start, end = self.owner_range(rank, world_size)
        yield from self.iter_range(start, end, chunk_rows=chunk_rows)

    def read_owner_into(self, rank, world_size, destination, *, chunk_rows=65_536):
        """Fill preallocated CPU BF16 owner storage and return Bridge's local view.

        The destination is supplied by the caller to avoid a second full owner
        tensor. A failed read may leave a partially filled destination; callers
        must discard it and not publish an import checkpoint.
        """
        start, end = self.owner_range(rank, world_size)
        if (not isinstance(destination, torch.Tensor) or destination.device.type != 'cpu'
                or destination.dtype != torch.bfloat16 or destination.shape != (end - start, self.width)
                or not destination.is_contiguous()):
            raise ValueError('destination must be a contiguous CPU BF16 tensor of owner shape')
        with torch.no_grad():
            for chunk in self.iter_range(start, end, chunk_rows=chunk_rows):
                destination[chunk.local_start:chunk.local_start + chunk.values.shape[0]].copy_(chunk.values)
        return {'local_rows': destination}

    def read_for_ep_embedding(self, embedding, destination, *, expected_group_size, chunk_rows=65_536):
        """Validate the live EP group and fill the local rows expected by Bridge.

        The pinned Bridge trusts its ``local_rows`` input. This wrapper checks
        the group-local rank, size and module geometry first, so a GLOBAL rank
        or an accidental EP8 table cannot silently be used for a WORLD16 table.
        """
        from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

        if not isinstance(embedding, FrozenEPNgramEmbedding) or not dist.is_initialized():
            raise ValueError('a live FrozenEPNgramEmbedding and process group are required')
        group = embedding.sharding_group
        if group is None or type(expected_group_size) is not int or expected_group_size < 1:
            raise ValueError('expected EP group size must be positive')
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        if (size != expected_group_size or rank < 0 or embedding.ep_rank != rank or embedding.ep_size != size
                or embedding.global_num_embeddings != self.total_rows or embedding.embedding_dim != self.width
                or embedding.local_num_embeddings != self.total_rows // size
                or embedding.weight.shape != (embedding.local_num_embeddings, self.width)
                or embedding.weight.dtype != torch.bfloat16):
            raise ValueError('PLE embedding placement or geometry disagrees with its live group')
        return self.read_owner_into(rank, size, destination, chunk_rows=chunk_rows)
