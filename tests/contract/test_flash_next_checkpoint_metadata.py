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
