"""Builder orchestration under a small meta-device structural proxy.

Pinned TE/GDN and vision constructors require CUDA even under a meta default
and are replaced here; their real construction must be tested on GPUs.
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder')
from qwen_sft.megatron.flash_next import builder


class QSALayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = nn.Module()
        self.self_attention.indexer = nn.Linear(2, 2, bias=False)
        self.self_attention.indexer.requires_grad_(False)


class GDNLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))


class Language(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        assert kwargs['pre_process'] is True and kwargs['post_process'] is True
        assert kwargs['hybrid_stack_spec'] == 'project-spec'
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([GDNLayer(), GDNLayer(), GDNLayer(), QSALayer()])


class VisualModel(nn.Module):
    def __init__(self, config, language_model, pg_collection, *, mtp):
        super().__init__()
        self.language_model = language_model
        self.vision_model = nn.Linear(2, 2, bias=False)
        self.mtp = mtp


class Config(SimpleNamespace):
    def finalize(self):
        self.finalized = True


def cfg():
    transformer = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                  context_parallel_size=1, expert_tensor_parallel_size=1,
                                  sequence_parallel=False, mtp_num_layers=None, fp8=None, fp4=None,
                                  moe_router_load_balancing_type='none', moe_aux_loss_coeff=0,
                                  linear_attention_freq=[1, 1, 1, 0], num_layers=4)
    return Config(transformer=transformer, vocab_size=128, hybrid_stack_spec=None,
                  params_dtype=torch.bfloat16, bf16=True, should_pad_vocab=False,
                  tensor_model_parallel_size=1, init_model_with_meta_device=True,
                  hybrid_layer_pattern='GGG*', seq_length=32, fp16_lm_cross_entropy=False,
                  logit_dtype=None, parallel_output=True, share_embeddings_and_output_weights=False,
                  position_embedding_type='rope', rotary_percent=0.5, rotary_base=10000,
                  seq_len_interpolation_factor=None, scatter_embedding_sequence_parallel=False,
                  mrope_section=[1, 1, 0])


@pytest.mark.parametrize('enabled', [False, True])
def test_meta_builder_registers_distinct_trainable_qsa_and_mtp(monkeypatch, enabled):
    calls = []
    monkeypatch.setattr(builder, 'FlashNextQSALayer', QSALayer)
    monkeypatch.setattr(builder, 'FlashNextLanguageModel', Language)
    monkeypatch.setattr(builder, 'FlashNextVLModel', VisualModel)
    monkeypatch.setattr(builder, 'flash_next_hybrid_stack_spec', lambda x: 'project-spec')
    monkeypatch.setattr(builder, 'logit_dtype_kwarg', lambda *args: {})
    def create_mtp(transformer, *, pg_collection, device, qsa_auxiliary):
        calls.append((transformer, pg_collection, device, qsa_auxiliary))
        adapter = nn.Module()
        adapter.decoder = nn.Module()
        adapter.decoder.layers = nn.ModuleList([QSALayer().to(device)])
        return adapter
    monkeypatch.setattr(builder, 'build_mtp_adapter', create_mtp)
    config = cfg()
    config.qsa_packed_shortcut = enabled
    model = builder.build_flash_next_vl_model(config, 'pg', query_chunk=32)
    assert config.finalized and calls == [(config.transformer, 'pg', torch.device('meta'), True)]
    assert model.language_model.flash_qsa_layer_indices == (3,)
    assert model.language_model.flash_qsa_query_chunk == 32
    assert model.language_model.flash_qsa_packed_shortcut is enabled
    assert model.language_model.decoder.layers[3].self_attention._flash_qsa_packed_shortcut is enabled
    assert model.mtp.decoder.layers[0].self_attention._flash_qsa_packed_shortcut is enabled
    assert all(p.requires_grad for p in model.language_model.decoder.layers[3].self_attention.indexer.parameters())
    assert all(p.device.type == 'meta' for p in model.parameters())
    assert model.vision_model.weight.dtype == torch.bfloat16
    assert model.mtp is not model.language_model.decoder.layers[3].self_attention.indexer


def test_builder_rejects_qsa_layer_schedule_mismatch(monkeypatch):
    monkeypatch.setattr(builder, 'FlashNextQSALayer', QSALayer)
    monkeypatch.setattr(builder, 'FlashNextLanguageModel', Language)
    monkeypatch.setattr(builder, 'flash_next_hybrid_stack_spec', lambda x: 'project-spec')
    monkeypatch.setattr(builder, 'logit_dtype_kwarg', lambda *args: {})
    config = cfg()
    config.transformer.linear_attention_freq = [1, 1, 0, 1]
    with pytest.raises(ValueError, match='QSA layers differ'):
        builder.build_flash_next_vl_model(config, 'pg')


@pytest.mark.parametrize('change', ['pp', 'cp', 'etp', 'precision', 'missing-groups', 'native-mtp', 'fp8'])
def test_builder_fails_closed_before_any_model_allocation(change):
    config = cfg()
    groups = 'pg'
    if change == 'pp':
        config.transformer.pipeline_model_parallel_size = 2
    elif change == 'cp':
        config.transformer.context_parallel_size = 2
    elif change == 'etp':
        config.transformer.expert_tensor_parallel_size = 2
    elif change == 'precision':
        config.params_dtype = torch.float32
    elif change == 'missing-groups':
        groups = None
    elif change == 'native-mtp':
        config.transformer.mtp_num_layers = 1
    else:
        config.transformer.fp8 = 'hybrid'
    with pytest.raises(ValueError):
        builder.build_flash_next_vl_model(config, groups)
