"""Ensure the project QSA spec does not alter the pinned GDN/PLE path."""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.modeling.layer_specs')
from megatron.bridge.models.qwen.qwen4_exp.modeling import layer_specs
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QwenSparseSelfAttention
from megatron.core.transformer.identity_op import IdentityOp
from qwen_sft.megatron.flash_next.hybrid_spec import flash_next_hybrid_stack_spec
from qwen_sft.megatron.flash_next.qsa_attention import FlashNextQSAAttention
from qwen_sft.megatron.flash_next.qsa_layer import FlashNextQSALayer


def cfg():
    return SimpleNamespace(pipeline_model_parallel_size=1, context_parallel_size=1,
                           tensor_model_parallel_size=1, expert_tensor_parallel_size=1,
                           qsa_indexer_n_heads=4, mtp_num_layers=None, num_layers=4)


def base_spec(*, qsa_ple=False, include_qsa=True):
    class FakeGDN:
        pass
    class FakePLE:
        pass
    sublayers = []
    for index in range(4):
        attention = QwenSparseSelfAttention if index == 3 and include_qsa else FakeGDN
        ple = FakePLE if index == 1 or (index == 3 and qsa_ple) else IdentityOp
        sub = SimpleNamespace(self_attention=SimpleNamespace(module=attention), per_layer_embedding=ple)
        sublayers.append(SimpleNamespace(submodules=sub))
    # Match the alias in the real pinned spec.
    template = SimpleNamespace(module=layer_specs.Qwen4ExpHybridLayer, params={'layer_specs': sublayers})
    return SimpleNamespace(submodules=SimpleNamespace(attention_layer=template, gdn_layer=template))


def test_only_attention_template_and_qsa_attention_are_replaced(monkeypatch):
    native = base_spec()
    original = native.submodules.attention_layer
    assert native.submodules.gdn_layer is original
    monkeypatch.setattr(layer_specs, 'get_qwen4_exp_hybrid_stack_spec', lambda _: native)
    result = flash_next_hybrid_stack_spec(cfg())
    attn, gdn = result.submodules.attention_layer, result.submodules.gdn_layer
    assert attn is not gdn and attn.module is FlashNextQSALayer
    assert gdn.module is layer_specs.Qwen4ExpHybridLayer
    assert attn.params['layer_specs'][3].submodules.self_attention.module is FlashNextQSAAttention
    assert gdn.params['layer_specs'][3].submodules.self_attention.module is QwenSparseSelfAttention
    assert attn.params['layer_specs'][1].submodules.per_layer_embedding is not IdentityOp
    assert gdn.params['layer_specs'][1].submodules.per_layer_embedding is not IdentityOp
    assert native.submodules.attention_layer is native.submodules.gdn_layer is original
    assert original.params['layer_specs'][3].submodules.self_attention.module is QwenSparseSelfAttention
    for index in range(3):
        assert attn.params['layer_specs'][index].submodules.self_attention.module is gdn.params['layer_specs'][index].submodules.self_attention.module


def test_invalid_or_incompatible_specs_fail_closed(monkeypatch):
    for bad in (base_spec(qsa_ple=True), base_spec(include_qsa=False)):
        monkeypatch.setattr(layer_specs, 'get_qwen4_exp_hybrid_stack_spec', lambda _, spec=bad: spec)
        with pytest.raises(ValueError, match='QSA'):
            flash_next_hybrid_stack_spec(cfg())
    for field, value in [('tensor_model_parallel_size', 2), ('mtp_num_layers', 1), ('qsa_indexer_n_heads', None)]:
        c = cfg()
        setattr(c, field, value)
        with pytest.raises(ValueError, match='requires'):
            flash_next_hybrid_stack_spec(c)


def test_real_pinned_config_preserves_36_gdn_12_qsa_and_ple(monkeypatch):
    root = Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4')
    if not root.exists():
        pytest.skip('local pinned 180B snapshot unavailable')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpGatedDeltaNet

    c = AutoBridge.from_hf_pretrained(root, text_only=False, local_files_only=True,
                                     trust_remote_code=True).get_model_config().transformer
    # The training recipe assigns ETP explicitly before the builder is invoked.
    c.expert_tensor_parallel_size = 1
    result = flash_next_hybrid_stack_spec(c)
    attn = result.submodules.attention_layer.params['layer_specs']
    gdn = result.submodules.gdn_layer.params['layer_specs']
    assert len(attn) == len(gdn) == 48
    assert [i for i, s in enumerate(attn) if s.submodules.self_attention.module is FlashNextQSAAttention] == list(range(3,48,4))
    assert [i for i, s in enumerate(gdn) if s.submodules.self_attention.module is Qwen4ExpGatedDeltaNet] == [i for i in range(48) if i % 4 != 3]
    assert [i for i, s in enumerate(gdn) if s.submodules.per_layer_embedding is not IdentityOp] == [1]
    assert all(gdn[i].submodules.self_attention.module is QwenSparseSelfAttention for i in range(3,48,4))
