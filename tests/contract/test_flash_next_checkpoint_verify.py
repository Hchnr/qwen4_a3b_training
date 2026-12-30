from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from qwen_sft.assets import inspect_weights
from qwen_sft.megatron.flash_next.checkpoint_verify import _compare_expert, _compare_tensor, _same_bytes
from qwen_sft.megatron.flash_next.grouped_import import copy_vocab_weight, read_grouped_expert
from megatron.bridge.conversion.param_mapping import AutoMapping, FusedExpertMapping, FusedGatedExpertMapping


def test_comparison_preserves_raw_bf16_bits_and_int64(tmp_path: Path):
    # NaNs with distinct payloads and signed zero must not be treated as equal.
    bf16 = torch.tensor([0, -32768, 32705, 32706], dtype=torch.int16).view(torch.bfloat16).reshape(2, 2)
    int64 = torch.tensor([[0, -1], [2**40, 7]], dtype=torch.int64)
    save_file({'bf16': bf16, 'i64': int64}, str(tmp_path / 'model.safetensors'))
    records = inspect_weights(tmp_path)
    _compare_tensor(tmp_path, 'bf16', records['bf16'], bf16.clone(), 1)
    _compare_tensor(tmp_path, 'i64', records['i64'], int64.clone(), 1)
    altered = bf16.clone().view(torch.int16)
    altered[1, 0] = 32706
    with pytest.raises(ValueError, match='bytes mismatch'):
        _compare_tensor(tmp_path, 'bf16', records['bf16'], altered.view(torch.bfloat16), 1)
    wrong = int64.clone()
    wrong[1, 0] += 1
    with pytest.raises(ValueError, match='bytes mismatch'):
        _compare_tensor(tmp_path, 'i64', records['i64'], wrong, 1)
    assert not _same_bytes(torch.tensor([0.0]), torch.tensor([-0.0]))


def test_comparison_rejects_shape_and_dtype(tmp_path: Path):
    value = torch.ones((3, 2), dtype=torch.bfloat16)
    save_file({'weight': value}, str(tmp_path / 'model.safetensors'))
    record = inspect_weights(tmp_path)['weight']
    with pytest.raises(ValueError, match='dtype/shape'):
        _compare_tensor(tmp_path, 'weight', record, value.float(), 2)
    with pytest.raises(ValueError, match='dtype/shape'):
        _compare_tensor(tmp_path, 'weight', record, value[:1], 2)


def test_grouped_expert_is_checked_against_its_own_rows(tmp_path: Path):
    value = torch.arange(24, dtype=torch.bfloat16).reshape(3, 4, 2)
    save_file({'weight': value}, str(tmp_path / 'model.safetensors'))
    record = inspect_weights(tmp_path)['weight']
    _compare_expert(tmp_path, 'weight', record, value[2], 2, 1)
    with pytest.raises(ValueError, match='bytes mismatch'):
        _compare_expert(tmp_path, 'weight', record, value[1], 2, 1)
    with pytest.raises(ValueError, match='geometry|source'):
        _compare_expert(tmp_path, 'weight', record, value[2], 3, 1)


@pytest.mark.parametrize('mapping_type', [FusedExpertMapping, FusedGatedExpertMapping])
def test_grouped_import_reads_only_named_expert_and_enforces_budget(tmp_path: Path, mapping_type):
    value = torch.arange(24, dtype=torch.bfloat16).reshape(3, 4, 2)
    save_file({'packed': value}, str(tmp_path / 'model.safetensors'))
    records = inspect_weights(tmp_path)
    mapping = mapping_type('decoder.experts.linear_fc1.weight2', 'packed')
    assert torch.equal(read_grouped_expert(tmp_path, records, mapping, max_expert_bytes=16), value[2])
    with pytest.raises(ValueError, match='byte budget'):
        read_grouped_expert(tmp_path, records, mapping, max_expert_bytes=15)
    outside = mapping_type('decoder.experts.linear_fc1.weight3', 'packed')
    with pytest.raises(ValueError, match='outside'):
        read_grouped_expert(tmp_path, records, outside, max_expert_bytes=16)


@pytest.mark.parametrize('hf_name,mg_name', [
    ('model.language_model.embed_tokens.weight', 'language_model.embedding.word_embeddings.weight'),
    ('lm_head.weight', 'language_model.output_layer.weight'),
])
def test_bounded_vocab_copy_checks_mapping_and_zero_pads(tmp_path: Path, hf_name, mg_name):
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        value = torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)
        save_file({hf_name: value}, str(tmp_path / 'model.safetensors'))
        records = inspect_weights(tmp_path)
        mapping = AutoMapping(mg_name, hf_name)
        mapping._tp_group = mapping.pp_group = dist.group.WORLD
        target = torch.nn.Parameter(torch.full((5, 2), 9, dtype=torch.bfloat16))
        task = SimpleNamespace(mapping=mapping, param_weight=target, global_param_name=mg_name,
                               megatron_module=object(), export_hook=None)
        copy_vocab_weight(tmp_path, records, task, max_chunk_bytes=4)
        assert torch.equal(target[:3], value)
        assert torch.equal(target[3:], torch.zeros((2, 2), dtype=torch.bfloat16))
        with pytest.raises(ValueError, match='budget'):
            copy_vocab_weight(tmp_path, records, task, max_chunk_bytes=3)
        task.global_param_name = 'wrong.weight'
        with pytest.raises(ValueError, match='mapping'):
            copy_vocab_weight(tmp_path, records, task, max_chunk_bytes=4)
    finally:
        dist.destroy_process_group()
