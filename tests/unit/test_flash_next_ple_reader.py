"""The PLE reader must stream exact owner rows, including physical padding."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qwen_sft.megatron.flash_next import ple_reader
from qwen_sft.megatron.flash_next.ple_reader import PLEShardReader


PREFIX = 'test.ple.shard_'


def make_snapshot(root, *, rows=3, width=4, count=4, last_rows=None):
    weight_map = {}
    all_tensors = []
    total_size = 0
    for first in range(0, count, 2):
        tensors = {}
        for shard in range(first, min(first + 2, count)):
            n = last_rows if shard == count - 1 and last_rows is not None else rows
            bits = (torch.arange(n * width, dtype=torch.int16).reshape(n, width) + shard * 100)
            if shard == 0:
                bits[0, 0] = -32768  # BF16 negative zero, to detect arithmetic-based reassembly.
            tensor = bits.view(torch.bfloat16)
            name = f'{PREFIX}{shard}.weight'
            tensors[name] = tensor
            weight_map[name] = f'part-{first // 2}.safetensors'
            all_tensors.append(tensor)
            total_size += tensor.numel() * tensor.element_size()
        save_file(tensors, str(root / f'part-{first // 2}.safetensors'))
    (root / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {'total_size': total_size}, 'weight_map': weight_map}))
    return torch.cat(all_tensors)


def test_owner_slices_match_logical_table_without_loading_other_shards(tmp_path, monkeypatch):
    expected = make_snapshot(tmp_path)
    reader = PLEShardReader(tmp_path, prefix=PREFIX, num_shards=4, shard_rows=3, width=4)
    real_open = ple_reader.safe_open
    opened = []

    def instrumented_open(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(ple_reader, 'safe_open', instrumented_open)
    # Three owners of four rows cross shard boundaries, including 3->4 and 7->8.
    for rank in range(3):
        opened.clear()
        start, end = reader.owner_range(rank, 3)
        out = torch.empty((end - start, 4), dtype=torch.bfloat16)
        result = reader.read_owner_into(rank, 3, out, chunk_rows=2)
        assert result['local_rows'] is out
        assert torch.equal(out.view(torch.int16), expected[start:end].view(torch.int16))
        first, last = start // 3, (end - 1) // 3
        assert opened == [reader.records[i].shard for i in range(first, last + 1)]
        chunks = list(reader.iter_owner_chunks(rank, 3, chunk_rows=2))
        assert all(chunk.values.shape[0] <= 2 for chunk in chunks)
        assert [chunk.global_start for chunk in chunks] == [start + chunk.local_start for chunk in chunks]
        assert sum(chunk.values.shape[0] for chunk in chunks) == end - start
    assert reader.owner_range(0, 3) == (0, 4)
    assert reader.owner_range(2, 3) == (8, 12)


def test_shape_dtype_owner_and_range_validation(tmp_path):
    make_snapshot(tmp_path, last_rows=2)
    reader = PLEShardReader(tmp_path, prefix=PREFIX, num_shards=4, shard_rows=3, width=4)
    assert reader.total_rows == 11
    assert reader.owner_range(10, 11) == (10, 11)
    for rank, world in ((0, 2), (-1, 11), (11, 11), (0, 0), (True, 11)):
        with pytest.raises(ValueError):
            reader.owner_range(rank, world)
    for start, end, size in ((-1, 2, 1), (0, 12, 1), (2, 1, 1), (0, 1, 0)):
        with pytest.raises(ValueError):
            list(reader.iter_range(start, end, chunk_rows=size))
    assert list(reader.iter_range(1, 1)) == []
    with pytest.raises(ValueError, match='destination'):
        reader.read_owner_into(0, 11, torch.empty((1, 4), dtype=torch.float32))
    with pytest.raises(ValueError, match='destination'):
        reader.read_owner_into(0, 11, torch.empty((1, 8), dtype=torch.bfloat16)[:, ::2])
    with pytest.raises(ValueError, match='shape or dtype'):
        PLEShardReader(tmp_path, prefix=PREFIX, num_shards=4, shard_rows=3, width=3)
    with pytest.raises(ValueError, match='numeric sequence'):
        PLEShardReader(tmp_path, prefix=PREFIX, num_shards=3, shard_rows=3, width=4)


def test_rank_local_rows_are_accepted_by_pinned_bridge(tmp_path):
    bridge = pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge')
    table = make_snapshot(tmp_path)
    reader = PLEShardReader(tmp_path, prefix=PREFIX, num_shards=4, shard_rows=3, width=4)
    out = torch.empty((4, 4), dtype=torch.bfloat16)
    local = reader.read_owner_into(1, 3, out, chunk_rows=1)
    module = torch.nn.Module()
    module.register_buffer('weight', torch.empty_like(out))
    mapping = bridge.PLENGramEmbeddingMapping('ple.weight', f'{PREFIX}{{}}.weight', num_shards=4)
    loaded = mapping.hf_to_megatron(local, module)
    assert loaded.data_ptr() == out.data_ptr()
    assert torch.equal(loaded.view(torch.int16), table[4:8].view(torch.int16))


def test_live_ep_group_is_checked_before_providing_bridge_rows(tmp_path):
    pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding')
    import torch.distributed as dist
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rendezvous"}', rank=0, world_size=1)
    try:
        table = make_snapshot(tmp_path)
        reader = PLEShardReader(tmp_path, prefix=PREFIX, num_shards=4, shard_rows=3, width=4)
        cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=True,
                              params_dtype=torch.bfloat16, perform_initialization=False)
        embedding = FrozenEPNgramEmbedding(cfg, 12, 4, init_method=lambda _: None,
                                           ep_group=dist.group.WORLD, expt_dp_group=dist.group.WORLD)
        out = torch.empty_like(embedding.weight)
        result = reader.read_for_ep_embedding(embedding, out, expected_group_size=1, chunk_rows=2)
        assert result['local_rows'] is out
        assert torch.equal(out.view(torch.int16), table.view(torch.int16))
        with pytest.raises(ValueError, match='placement or geometry'):
            reader.read_for_ep_embedding(embedding, out, expected_group_size=16)
        embedding.ep_rank = 1
        with pytest.raises(ValueError, match='placement or geometry'):
            reader.read_for_ep_embedding(embedding, out, expected_group_size=1)
    finally:
        dist.destroy_process_group()


def test_real_pinned_headers_and_two_row_boundary_slices():
    root = Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4')
    if not root.exists():
        pytest.skip('local pinned 180B snapshot unavailable')
    reader = PLEShardReader(root)
    assert reader.total_rows == 320_001_536
    assert reader.owner_range(0, 16) == (0, 20_000_096)
    assert reader.owner_range(15, 16) == (300_001_440, 320_001_536)
    # One owner has >2^31 flattened elements, and high owner offsets need int64.
    assert 20_000_096 * 160 > 2**31 and reader.owner_range(15, 16)[0] * 160 > 2**31
    for pos in (0, 2_500_012 - 1, 20_000_096 - 1, reader.total_rows - 2):
        chunks = list(reader.iter_range(pos, pos + 2, chunk_rows=1))
        assert sum(chunk.values.shape[0] for chunk in chunks) == 2
        for chunk in chunks:
            key = f'{reader.prefix}{chunk.shard_index}.weight'
            with safe_open(str(root / reader.records[chunk.shard_index].shard), framework='pt', device='cpu') as f:
                expected = f.get_slice(key)[chunk.shard_start:chunk.shard_start + 1, :]
            assert torch.equal(chunk.values.view(torch.int16), expected.view(torch.int16))
