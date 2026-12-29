"""Contract checks against the pinned Megatron Bridge mapping machinery."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.bridge.conversion.param_mapping")
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.param_mapping import AutoMapping, QKVMapping

from qwen_sft.megatron.flash_next.bridge import extend_mtp_registry, mtp_mappings


def _hf_keys(mappings):
    keys = set()
    for mapping in mappings:
        values = mapping.hf_param.values() if isinstance(mapping.hf_param, dict) else (mapping.hf_param,)
        keys.update(values)
    return keys


def test_all_31_actual_mtp_keys_are_mapped_without_backbone_aliases():
    root = Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4')
    if not root.exists():
        pytest.skip('local pinned 180B snapshot unavailable')
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    expected = {key for key in index if key.startswith('mtp.')}
    mappings = mtp_mappings()
    assert len(expected) == 31
    assert _hf_keys(mappings) == expected
    assert all(x.megatron_param.startswith('mtp.') for x in mappings)
    assert all(not isinstance(x.hf_param, str) or not x.hf_param.startswith('model.') for x in mappings)


def test_registry_resolves_exact_mtp_layers_and_expert_paths():
    registry = MegatronMappingRegistry(*mtp_mappings())
    names = {
        'mtp.fusion.fc_hidden.weight': 'mtp.fc_hidden.weight',
        'mtp.decoder.final_norm.hc_norm.weight': 'mtp.hyper_connection_mixer.hc_norm.weight',
        'mtp.decoder.layers.0.mlp.router.weight': 'mtp.layers.0.mlp.gate.weight',
        'mtp.decoder.layers.0.mlp.experts.local_experts.63.linear_fc1.weight': 'mtp.layers.0.mlp.experts.gate_up_proj',
        'mtp.decoder.layers.0.mlp.experts.linear_fc1.weight511': 'mtp.layers.0.mlp.experts.gate_up_proj',
        'mtp.decoder.layers.0.mlp.experts.local_experts.63.linear_fc2.weight': 'mtp.layers.0.mlp.experts.down_proj',
        'mtp.decoder.layers.0.mlp.experts.linear_fc2.weight511': 'mtp.layers.0.mlp.experts.down_proj',
    }
    for name, expected in names.items():
        actual = registry.megatron_to_hf_lookup(name)
        assert actual is not None and actual.hf_param == expected
    assert registry.megatron_to_hf_lookup('mtp.decoder.layers.1.mlp.router.weight') is None
    qkv = registry.megatron_to_hf_lookup('mtp.decoder.layers.0.self_attention.linear_qkv.weight')
    assert isinstance(qkv, QKVMapping)
    assert qkv.hf_param == {k: f'mtp.layers.0.self_attn.{k}_proj.weight' for k in 'qkv'}


def test_extension_keeps_base_and_refuses_double_registration():
    base = MegatronMappingRegistry(AutoMapping('unrelated.weight', 'source.weight'))
    registry = extend_mtp_registry(base)
    assert registry.megatron_to_hf_lookup('unrelated.weight').hf_param == 'source.weight'
    assert registry.megatron_to_hf_lookup('mtp.fusion.fc_hidden.weight').hf_param == 'mtp.fc_hidden.weight'
    assert base.megatron_to_hf_lookup('mtp.fusion.fc_hidden.weight') is None
    with pytest.raises(ValueError, match='already have mappings'):
        extend_mtp_registry(registry)
    with pytest.raises(ValueError, match='concrete'):
        mtp_mappings(root='mtp.*')


def test_qkv_gated_group_order_and_roundtrip(monkeypatch):
    registry = MegatronMappingRegistry(*mtp_mappings())
    m = registry.megatron_to_hf_lookup('mtp.decoder.layers.0.self_attention.linear_qkv.weight')
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_attention_heads=4, num_query_groups=2, kv_channels=2,
                                   hidden_size=3, attention_output_gate=True)
    # TP1 transport is an identity. Test the real QKVMapping packing separately
    # from collectives, including headwise interleaved query/output gate rows.
    monkeypatch.setattr(m._tp_mapping, 'hf_to_megatron', lambda tensor, module: tensor)
    monkeypatch.setattr(m._tp_mapping, 'megatron_to_hf', lambda tensor, module: {'packed': tensor})
    monkeypatch.setattr(m, 'broadcast_obj_from_pp_rank', lambda x, _: x)
    q = torch.arange(16*3).reshape(16, 3)
    k = 1000 + torch.arange(4*3).reshape(4, 3)
    v = 2000 + torch.arange(4*3).reshape(4, 3)
    packed = m.hf_to_megatron({'q': q, 'k': k, 'v': v}, model)
    qh = q.reshape(4, 4, 3)
    expected = torch.cat([qh[:2,:2].reshape(-1,3), qh[:2,2:].reshape(-1,3), k[:2], v[:2],
                          qh[2:,:2].reshape(-1,3), qh[2:,2:].reshape(-1,3), k[2:], v[2:]])
    assert torch.equal(packed, expected)
    out = m.megatron_to_hf(packed, model)
    assert torch.equal(out[m.hf_param['q']], q)
    assert torch.equal(out[m.hf_param['k']], k)
    assert torch.equal(out[m.hf_param['v']], v)


def test_packed_expert_mapping_selects_global_id_and_keeps_gate_up(monkeypatch):
    registry = MegatronMappingRegistry(*mtp_mappings())
    m = registry.megatron_to_hf_lookup('mtp.decoder.layers.0.mlp.experts.local_experts.3.linear_fc1.weight')
    model = torch.nn.Module()
    model.mtp = torch.nn.Module()
    model.mtp.decoder = torch.nn.Module()
    model.mtp.decoder.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.mtp.decoder.layers[0].mlp = torch.nn.Module()
    model.mtp.decoder.layers[0].mlp.experts = torch.nn.Module()
    model.mtp.decoder.layers[0].mlp.experts.local_experts = torch.nn.ModuleList(
        [torch.nn.Module() for _ in range(4)])
    for expert in model.mtp.decoder.layers[0].mlp.experts.local_experts:
        expert.linear_fc1 = torch.nn.Linear(3, 4, bias=False)
    weights = torch.arange(4*4*3).reshape(4, 4, 3)
    monkeypatch.setattr(m._gated_mapping, 'hf_to_megatron', lambda values, _: values)
    parts = m.hf_to_megatron(weights, model)
    assert torch.equal(parts['gate'], weights[3,:2])
    assert torch.equal(parts['up'], weights[3,2:])
    # A wrong expert would still be shape-compatible, so compare actual values.
    assert not torch.equal(parts['gate'], weights[0,:2])


def test_packed_expert_export_reassembles_gate_and_up(monkeypatch):
    registry = MegatronMappingRegistry(*mtp_mappings())
    m = registry.megatron_to_hf_lookup('mtp.decoder.layers.0.mlp.experts.local_experts.3.linear_fc1.weight')
    gate = torch.arange(6).reshape(2, 3)
    up = 100 + torch.arange(6).reshape(2, 3)
    monkeypatch.setattr(m._gated_mapping, 'megatron_to_hf',
                        lambda _, __: {f'{m.hf_param}.gate': gate, f'{m.hf_param}.up': up})
    out = m.megatron_to_hf(torch.zeros((4, 3)), torch.nn.Module())
    assert torch.equal(out[m.hf_param], torch.cat([gate, up]))
