from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp

from qwen_sft.megatron.flash_next.checkpoint_metadata import audit_torch_dist_storage


def test_audit_reads_real_dcp_metadata_and_rejects_truncated_shard(tmp_path: Path):
    checkpoint = tmp_path / 'checkpoint'
    dcp.save({'table': torch.arange(16, dtype=torch.bfloat16).reshape(8, 2),
              'index': torch.arange(4, dtype=torch.int64)}, checkpoint_id=checkpoint)
    report = audit_torch_dist_storage(checkpoint)
    assert report['tensor_entries'] == 2 and report['tensor_chunks'] == 2
    assert len(report['storage_files']) == 1
    shard = checkpoint / report['storage_files'][0]
    with shard.open('r+b') as stream:
        stream.truncate(shard.stat().st_size - 1)
    with pytest.raises(ValueError, match='storage extent'):
        audit_torch_dist_storage(checkpoint)


def test_audit_rejects_equal_volume_with_overlapping_chunks(tmp_path: Path, monkeypatch):
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import (
        ChunkStorageMetadata, MetadataIndex, TensorProperties, TensorStorageMetadata,
    )

    (tmp_path / 'shard').write_bytes(b'x' * 16)
    item = TensorStorageMetadata(properties=TensorProperties(dtype=torch.bfloat16), size=torch.Size([4]),
                                 chunks=[ChunkStorageMetadata(torch.Size([0]), torch.Size([2])),
                                         ChunkStorageMetadata(torch.Size([1]), torch.Size([2]))])
    metadata = SimpleNamespace(state_dict_metadata={'weight': item}, storage_data={
        MetadataIndex('weight', torch.Size([0])): SimpleNamespace(relative_path='shard', offset=0, length=8),
        MetadataIndex('weight', torch.Size([1])): SimpleNamespace(relative_path='shard', offset=8, length=8),
    })
    monkeypatch.setattr(FileSystemReader, 'read_metadata', lambda _self: metadata)
    with pytest.raises(ValueError, match='overlapping'):
        audit_torch_dist_storage(tmp_path)


def test_many_extents_use_bounded_stats_per_file(tmp_path: Path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint'
    dcp.save({f'weight_{i}': torch.arange(3, dtype=torch.float32) for i in range(128)},
             checkpoint_id=checkpoint)
    calls = []
    original = Path.stat

    def count_stat(path, *args, **kwargs):
        if path.suffix == '.distcp':
            calls.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', count_stat)
    report = audit_torch_dist_storage(checkpoint)
    assert report['tensor_chunks'] == 128
    assert len(report['storage_files']) == 1
    assert len(calls) == 2  # one initial and one final stat for the only shard


def test_audit_rejects_file_changed_during_scan(tmp_path: Path, monkeypatch):
    import os
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import (
        ChunkStorageMetadata, MetadataIndex, TensorProperties, TensorStorageMetadata,
    )

    shard = tmp_path / 'shard'
    shard.write_bytes(b'x' * 16)
    original_mtime_ns = shard.stat().st_mtime_ns
    item = TensorStorageMetadata(properties=TensorProperties(dtype=torch.bfloat16), size=torch.Size([4]),
                                 chunks=[ChunkStorageMetadata(torch.Size([0]), torch.Size([2])),
                                         ChunkStorageMetadata(torch.Size([2]), torch.Size([2]))])
    records = [
        (MetadataIndex('weight', torch.Size([0])), SimpleNamespace(relative_path='shard', offset=0, length=8)),
        (MetadataIndex('weight', torch.Size([2])), SimpleNamespace(relative_path='shard', offset=8, length=8)),
    ]
    class ChangingStorage:
        def items(self):
            yield records[0]
            shard.write_bytes(b'y' * 16)
            os.utime(shard, ns=(original_mtime_ns, original_mtime_ns + 1_000_000_000))
            yield records[1]
        def __len__(self):
            return len(records)
    metadata = SimpleNamespace(state_dict_metadata={'weight': item}, storage_data=ChangingStorage())
    monkeypatch.setattr(FileSystemReader, 'read_metadata', lambda _self: metadata)
    with pytest.raises(ValueError, match='changed during audit'):
        audit_torch_dist_storage(tmp_path)


def test_audit_rejects_storage_outside_checkpoint_root(tmp_path: Path, monkeypatch):
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import MetadataIndex

    root = tmp_path / 'checkpoint'
    root.mkdir()
    (tmp_path / 'external').write_bytes(b'x' * 8)
    metadata = SimpleNamespace(state_dict_metadata={}, storage_data={
        MetadataIndex('weight', torch.Size([0])): SimpleNamespace(relative_path='../external', offset=0, length=8),
    })
    monkeypatch.setattr(FileSystemReader, 'read_metadata', lambda _self: metadata)
    with pytest.raises(ValueError, match='invalid checkpoint storage file'):
        audit_torch_dist_storage(root)
