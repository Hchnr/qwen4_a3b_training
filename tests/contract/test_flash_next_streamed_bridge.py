"""Exercise the pinned HF-to-Megatron conversion loop with a local PLE reader."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge')
from megatron.bridge.conversion.model_bridge import WeightConversionTask
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import PLENGramEmbeddingMapping, Qwen4ExpBridge

from qwen_sft.megatron.flash_next.ple_reader import PLE_PREFIX, PLEShardReader
from qwen_sft.megatron.flash_next.streamed_bridge import StreamedPLEQwen4Bridge


def snapshot(root):
    names = {}
    tensors = []
    for i in range(4):
        bits = (torch.arange(12, dtype=torch.int16).reshape(3, 4) + i * 100)
        if i == 0:
            bits[0, 0] = -32768
        value = bits.view(torch.bfloat16)
        key = f'{PLE_PREFIX}{i}.weight'
        file = f'part-{i}.safetensors'
        save_file({key: value}, str(root / file))
        names[key] = file
        tensors.append(value)
    (root / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {'total_size': 4 * 3 * 4 * 2}, 'weight_map': names}))
    return torch.cat(tensors)


@pytest.fixture
def group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def make_import(tmp_path, group):
    table = snapshot(tmp_path)
    reader = PLEShardReader(tmp_path, num_shards=4, shard_rows=3, width=4)
    cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=True,
                          params_dtype=torch.bfloat16, perform_initialization=False)
    embedding = FrozenEPNgramEmbedding(cfg, 12, 4, init_method=lambda _: None,
                                       ep_group=group, expt_dp_group=group)
    model = torch.nn.Module()
    model.embedding = embedding
    model.normal = torch.nn.Linear(4, 2, bias=False, dtype=torch.bfloat16)
    destination = torch.empty((12, 4), dtype=torch.bfloat16)
    bridge = StreamedPLEQwen4Bridge(reader, embedding, destination, expected_group_size=1, chunk_rows=2)
    return table, reader, embedding, model, destination, bridge


class NoPLERead(dict):
    def __getitem__(self, key):
        if key.startswith(PLE_PREFIX):
            raise AssertionError(f'generic state must not load the PLE tensor {key}')
        return super().__getitem__(key)


def task_for_ple(embedding, reader, *, target=None):
    mapping = PLENGramEmbeddingMapping('embedding.weight', f'{reader.prefix}{{}}.weight',
                                       num_shards=reader.num_shards)
    owner = embedding if target is None else target
    return WeightConversionTask(param_name='embedding.weight', global_param_name='embedding.weight',
                                mapping=mapping, megatron_module=owner, param_weight=owner.weight)


def test_actual_pinned_task_loop_uses_streamed_owner_and_other_weights_normally(tmp_path, group, monkeypatch):
    table, reader, embedding, model, destination, bridge = make_import(tmp_path, group)
    other = torch.arange(8, dtype=torch.float32).reshape(2, 4).bfloat16()
    state = NoPLERead({'normal.weight': other})
    hf = SimpleNamespace(model_name_or_path=str(tmp_path), state=state)
    normal = WeightConversionTask(param_name='normal.weight', global_param_name='normal.weight',
                                  mapping=ReplicatedMapping('normal.weight', 'normal.weight'),
                                  megatron_module=model.normal, param_weight=model.normal.weight)
    ple = task_for_ple(embedding, reader)
    # An upstream local_rows mapping normally performs rows.to(target.device),
    # which would allocate another full GPU owner shard. This project bridge
    # must hand the CPU source directly to the real task loop's copy_.
    def no_full_owner_device_copy(*_args, **_kwargs):
        raise AssertionError('must not invoke upstream local_rows .to(target.device)')
    monkeypatch.setattr(ple.mapping, 'hf_to_megatron', no_full_owner_device_copy)
    # Isolate the actual upstream conversion-task loop from full-model task
    # discovery and its unavailable 180B parameters.
    monkeypatch.setattr(bridge, 'build_conversion_tasks', lambda _hf, _models: [normal, ple])
    monkeypatch.setattr(bridge, 'finalize_hf_import', lambda _models: None)
    result = bridge.load_weights_hf_to_megatron(hf, [model])
    assert result == [model] and bridge._ple_load_count == 1
    assert torch.equal(model.normal.weight, other)
    assert torch.equal(embedding.weight.view(torch.int16), table.view(torch.int16))
    assert torch.equal(destination.view(torch.int16), table.view(torch.int16))
    with pytest.raises(RuntimeError, match='single-use'):
        bridge.load_weights_hf_to_megatron(hf, [model])


def test_rejects_foreign_source_mismatches_and_reused_bridge(tmp_path, group):
    _, _, _, model, _, bridge = make_import(tmp_path, group)
    other = tmp_path / 'other'
    other.mkdir()
    with pytest.raises(ValueError, match='source differs'):
        bridge.load_weights_hf_to_megatron(SimpleNamespace(model_name_or_path=other), [model])
    with pytest.raises(RuntimeError, match='single-use'):
        bridge.load_weights_hf_to_megatron(SimpleNamespace(model_name_or_path=tmp_path), [model])


def test_optional_mtp_registry_is_composed_before_process_groups(tmp_path, group, monkeypatch):
    _, _, _, _, _, bridge = make_import(tmp_path, group)
    base = MegatronMappingRegistry(ReplicatedMapping('normal.weight', 'normal.weight'))
    monkeypatch.setattr(Qwen4ExpBridge, 'mapping_registry', lambda _: base)
    assert bridge.mapping_registry() is base
    bridge.mtp_root = 'mtp'
    registry = bridge.mapping_registry()
    assert registry.megatron_to_hf_lookup('normal.weight').hf_param == 'normal.weight'
    assert registry.megatron_to_hf_lookup('mtp.fusion.fc_hidden.weight').hf_param == 'mtp.fc_hidden.weight'
    assert base.megatron_to_hf_lookup('mtp.fusion.fc_hidden.weight') is None


def test_same_embedding_cannot_be_registered_twice(tmp_path, group):
    _, _, embedding, model, _, bridge = make_import(tmp_path, group)
    model.second_embedding_reference = embedding
    hf = SimpleNamespace(model_name_or_path=str(tmp_path), state=NoPLERead())
    with pytest.raises(ValueError, match='exactly one verified PLE embedding'):
        bridge.load_weights_hf_to_megatron(hf, [model])


@pytest.mark.parametrize('kind', ['parameter', 'buffer'])
def test_meta_tensor_fails_before_any_conversion(tmp_path, group, monkeypatch, kind):
    _, _, _, model, _, bridge = make_import(tmp_path, group)
    if kind == 'parameter':
        model.normal.weight = torch.nn.Parameter(torch.empty((2, 4), device='meta', dtype=torch.bfloat16))
    else:
        model.register_buffer('unmaterialized', torch.empty(1, device='meta'))
    monkeypatch.setattr(bridge, 'build_conversion_tasks', lambda *_: pytest.fail('conversion must not begin'))
    hf = SimpleNamespace(model_name_or_path=str(tmp_path), state=NoPLERead())
    with pytest.raises(RuntimeError, match=f'requires materialized parameters and buffers.*{kind}'):
        bridge.load_weights_hf_to_megatron(hf, [model])
    assert bridge._ple_load_count == 0
    with pytest.raises(RuntimeError, match='single-use'):
        bridge.load_weights_hf_to_megatron(hf, [model])


def test_wrong_ple_task_target_fails_without_copying(tmp_path, group, monkeypatch):
    _, reader, embedding, model, _, bridge = make_import(tmp_path, group)
    bad_target = torch.nn.Linear(4, 12, bias=False, dtype=torch.bfloat16)
    before = bad_target.weight.detach().clone()
    task = task_for_ple(embedding, reader, target=bad_target)
    monkeypatch.setattr(bridge, 'build_conversion_tasks', lambda _hf, _models: [task])
    monkeypatch.setattr(bridge, 'finalize_hf_import', lambda _models: None)
    hf = SimpleNamespace(model_name_or_path=str(tmp_path), state=NoPLERead())
    with pytest.raises(ValueError, match='does not own'):
        bridge.load_weights_hf_to_megatron(hf, [model])
    assert torch.equal(before, bad_target.weight)


@pytest.mark.parametrize('mode', ['missing', 'wrong-shards', 'duplicate'])
def test_missing_wrong_or_duplicate_ple_tasks_are_rejected(tmp_path, group, monkeypatch, mode):
    _, reader, embedding, model, _, bridge = make_import(tmp_path, group)
    task = task_for_ple(embedding, reader)
    if mode == 'missing':
        tasks = []
        message = 'exactly one streamed PLE'
    elif mode == 'wrong-shards':
        task = WeightConversionTask(param_name=task.param_name, global_param_name=task.global_param_name,
                                    mapping=PLENGramEmbeddingMapping('embedding.weight', f'{reader.prefix}{{}}.weight',
                                                                    num_shards=3),
                                    megatron_module=embedding, param_weight=embedding.weight)
        tasks = [task]
        message = 'task names do not match'
    else:
        tasks = [task, task]
        message = 'requested more than once'
    monkeypatch.setattr(bridge, 'build_conversion_tasks', lambda _hf, _models: tasks)
    monkeypatch.setattr(bridge, 'finalize_hf_import', lambda _models: None)
    hf = SimpleNamespace(model_name_or_path=str(tmp_path), state=NoPLERead())
    with pytest.raises((ValueError, RuntimeError), match=message):
        bridge.load_weights_hf_to_megatron(hf, [model])
    # On any failure the caller must discard the potentially partially loaded
    # model, and the bridge cannot be used to publish a subsequent import.
    with pytest.raises(RuntimeError, match='single-use'):
        bridge.load_weights_hf_to_megatron(hf, [model])
