"""Construction and execution contracts for the standalone MTP adapter."""

from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
from torch import nn

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.modeling.layer_specs')
from megatron.bridge.models.qwen.qwen4_exp.modeling import gated_residual, layer_specs, model
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QwenSparseSelfAttention
from megatron.core.transformer.identity_op import IdentityOp

from qwen_sft.megatron.flash_next import mtp_decoder


def config():
    return SimpleNamespace(pipeline_model_parallel_size=1, context_parallel_size=1,
                           tensor_model_parallel_size=1, expert_tensor_parallel_size=1,
                           num_moe_experts=16, qsa_indexer_n_heads=4,
                           mhc_num_residual_streams=4, mhc_variant='gated_residual',
                           enable_mhc_connections=False, mtp_num_layers=None,
                           moe_router_load_balancing_type='none', moe_aux_loss_coeff=0,
                           hidden_size=3, layernorm_epsilon=1e-6, params_dtype=torch.float64)


def test_selects_qsa_spec_without_ple_and_keeps_original_unmodified(monkeypatch):
    def make_sub(attn, ple):
        return SimpleNamespace(self_attention=SimpleNamespace(module=attn), per_layer_embedding=ple,
                               marker=['original'])
    first = make_sub(QwenSparseSelfAttention, object())
    chosen = make_sub(QwenSparseSelfAttention, IdentityOp)
    monkeypatch.setattr(layer_specs, 'get_qwen4_exp_block_spec', lambda _: SimpleNamespace(
        layer_specs=[SimpleNamespace(submodules=first), SimpleNamespace(submodules=chosen)]))
    result = mtp_decoder._qsa_layer_submodules(config())
    assert result is not chosen and result.marker == ['original']
    result.marker.append('changed')
    assert chosen.marker == ['original']
    monkeypatch.setattr(layer_specs, 'get_qwen4_exp_block_spec', lambda _: SimpleNamespace(
        layer_specs=[SimpleNamespace(submodules=first)]))
    with pytest.raises(ValueError, match='without PLE'):
        mtp_decoder._qsa_layer_submodules(config())


def test_adapter_runs_fusion_decoder_and_mixer_with_gradients(monkeypatch):
    marker = object()
    calls = []
    monkeypatch.setattr(mtp_decoder, '_qsa_layer_submodules', lambda cfg: marker)

    class ProxyLayer(nn.Module):
        def __init__(self, *, config, submodules, layer_number, pg_collection, name):
            super().__init__()
            assert submodules is marker and layer_number == 1 and pg_collection == 'pg'
            assert name == 'mtp.decoder.layers.0'
            self.scale = nn.Parameter(torch.tensor(1.25, dtype=config.params_dtype))

        def forward(self, hidden, **kwargs):
            calls.append(kwargs)
            return hidden * self.scale, None

    class ProxyMixer(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.width = cfg.hidden_size

        def forward(self, hidden):
            return hidden.reshape(*hidden.shape[:-1], 4, self.width).mean(-2)

    monkeypatch.setattr(model, 'Qwen4ExpTransformerLayer', ProxyLayer)
    monkeypatch.setattr(gated_residual, 'GatedResidualOutputMixer', ProxyMixer)
    adapter = mtp_decoder.build_mtp_adapter(config(), pg_collection='pg', device='cpu')
    trunk = torch.randn(5, 1, 12, dtype=torch.float64, requires_grad=True)
    embeds = torch.randn(5, 1, 3, dtype=torch.float64, requires_grad=True)
    rotary, packed = object(), object()
    out = adapter(trunk, embeds, rotary_pos_emb=rotary, packed_seq_params=packed)
    assert out.shape == (5, 1, 3)
    out.square().sum().backward()
    assert trunk.grad.abs().sum() > 0 and embeds.grad.abs().sum() > 0
    assert adapter.decoder.layers[0].scale.grad.abs().item() > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.fusion.parameters())
    assert calls == [{'attention_mask': None, 'rotary_pos_emb': rotary, 'packed_seq_params': packed}]
    names = set(adapter.state_dict())
    assert {p.device for p in adapter.parameters()} == {torch.device('cpu')}
    assert {'fusion.pre_fc_norm_embedding.weight', 'fusion.pre_fc_norm_hidden.weight',
            'fusion.fc_embedding.weight', 'fusion.fc_hidden.weight', 'decoder.layers.0.scale'} <= names
    assert not any('embedding.word_embeddings' in n or 'output_layer' in n for n in names)


@pytest.mark.parametrize('field,value', [('pipeline_model_parallel_size', 2),
                                         ('expert_tensor_parallel_size', 2),
                                         ('num_moe_experts', None),
                                         ('mtp_num_layers', 1),
                                         ('moe_aux_loss_coeff', 0.1)])
def test_factory_rejects_unverified_modes(field, value):
    cfg = config()
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        mtp_decoder.build_mtp_adapter(cfg, pg_collection='pg', device='cpu')


def test_factory_builds_on_meta_and_rejects_mixed_device(monkeypatch):
    monkeypatch.setattr(mtp_decoder, '_qsa_layer_submodules', lambda _: object())

    class ProxyLayer(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

    class ProxyMixer(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

    monkeypatch.setattr(model, 'Qwen4ExpTransformerLayer', ProxyLayer)
    monkeypatch.setattr(gated_residual, 'GatedResidualOutputMixer', ProxyMixer)
    adapter = mtp_decoder.build_mtp_adapter(config(), pg_collection='pg', device='meta')
    assert {p.device for p in adapter.parameters()} == {torch.device('meta')}

    class MisplacedMixer(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, device='cpu'))

    monkeypatch.setattr(gated_residual, 'GatedResidualOutputMixer', MisplacedMixer)
    with pytest.raises(RuntimeError, match='did not build on requested device'):
        mtp_decoder.build_mtp_adapter(config(), pg_collection='pg', device='meta')


def test_real_pinned_config_uses_qsa_and_moe_without_ple(monkeypatch):
    root = Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4')
    if not root.exists():
        pytest.skip('local pinned 180B snapshot unavailable')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    from megatron.bridge import AutoBridge
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import GatedResidualHyperConnection

    cfg = AutoBridge.from_hf_pretrained(root, text_only=False, local_files_only=True,
                                        trust_remote_code=True).get_model_config().transformer
    spec = mtp_decoder._qsa_layer_submodules(cfg)
    assert spec.self_attention.module is QwenSparseSelfAttention
    assert spec.mlp.func is MoELayer
    assert spec.per_layer_embedding is IdentityOp
    assert spec.self_attention_hyper_connection is GatedResidualHyperConnection
    assert spec.mlp_hyper_connection is GatedResidualHyperConnection


def test_factory_selects_trainable_qsa_attention_before_wrapping(monkeypatch):
    from qwen_sft.megatron.flash_next import qsa_attention, qsa_layer

    submodules = SimpleNamespace(self_attention=SimpleNamespace(module=QwenSparseSelfAttention))
    monkeypatch.setattr(mtp_decoder, '_qsa_layer_submodules', lambda _: submodules)
    class ProxyLayer(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs['submodules'].self_attention.module is qsa_attention.FlashNextQSAAttention
            self.self_attention = nn.Module()
            self.self_attention.indexer = nn.Linear(2, 2, bias=False)
            self.self_attention.indexer.requires_grad_(False)
        def forward(self, hidden, **kwargs):
            assert kwargs['mtp'] is True
            return hidden, hidden.square().sum()
    class ProxyMixer(nn.Module):
        def __init__(self, cfg):
            super().__init__()
        def forward(self, hidden):
            return hidden.reshape(*hidden.shape[:-1], 4, 3).mean(-2)
    monkeypatch.setattr(qsa_layer, 'FlashNextQSAMTPLayer', ProxyLayer)
    monkeypatch.setattr(gated_residual, 'GatedResidualOutputMixer', ProxyMixer)
    adapter = mtp_decoder.build_mtp_adapter(config(), pg_collection='pg', device='cpu', qsa_auxiliary=True)
    assert adapter.decoder.qsa_auxiliary
    assert all(p.requires_grad for p in adapter.decoder.layers[0].self_attention.indexer.parameters())
    hidden = torch.randn(8, 1, 12, dtype=torch.float64)
    embedding = torch.randn(8, 1, 3, dtype=torch.float64)
    output, kl = adapter(hidden, embedding, segment_lengths=[8])
    assert output.shape == (8, 1, 3) and kl.ndim == 0
