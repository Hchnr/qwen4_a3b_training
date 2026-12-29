import pytest

from qwen_sft.assets import (
    DENSE_HF_REVISIONS,
    MODEL_SPECS,
    PINNED_MODEL_HASHES,
    QWEN35_HF_REVISION,
    QWEN38_HF_REVISION,
    QWEN38_FLASH_NEXT_HF_REVISION,
    QWEN4_HF_REVISION,
    model_spec,
)
from qwen_sft.config import ModelSettings


def test_model_specs_are_consistent():
    assert set(MODEL_SPECS) == {QWEN4_HF_REVISION, QWEN38_HF_REVISION, QWEN35_HF_REVISION, QWEN38_FLASH_NEXT_HF_REVISION}
    assert set(PINNED_MODEL_HASHES) == set(MODEL_SPECS)
    assert DENSE_HF_REVISIONS == frozenset({QWEN38_HF_REVISION, QWEN35_HF_REVISION})
    for revision, spec in MODEL_SPECS.items():
        assert spec.revision == revision
        assert PINNED_MODEL_HASHES[revision] is spec.hashes
        tensors, shards, mtp = spec.inventory
        assert tensors > 0 and shards > 0 and mtp > 0
        if spec.dense:
            assert spec.megatron_layers and spec.hidden_size
            assert spec.attention_heads and spec.query_groups
            assert spec.chat_template
        elif spec.key == "qwen4":
            assert spec.megatron_layers is None
            assert spec.chat_template is None
        else:
            assert (spec.megatron_layers, spec.hidden_size, spec.attention_heads, spec.query_groups) == (48, 2560, 24, 2)


def test_model_settings_resolve_properties_from_registry():
    dense = ModelSettings(hf_path="/unused", hf_revision=QWEN35_HF_REVISION)
    assert dense.spec is MODEL_SPECS[QWEN35_HF_REVISION]
    assert dense.is_dense and dense.is_qwen35 and not dense.is_qwen38
    legacy_dense = ModelSettings(hf_path="/unused", hf_revision=QWEN38_HF_REVISION)
    assert legacy_dense.is_dense and legacy_dense.is_qwen38 and not legacy_dense.is_qwen35
    moe = ModelSettings(hf_path="/unused", hf_revision=QWEN4_HF_REVISION)
    assert not moe.is_dense and not moe.is_qwen35 and not moe.is_qwen38
    flash = ModelSettings(hf_path="/unused", hf_revision=QWEN38_FLASH_NEXT_HF_REVISION)
    assert flash.is_flash_next and not flash.is_dense and not flash.is_qwen38
    unknown = ModelSettings(hf_path="/unused", hf_revision="0" * 40)
    assert unknown.spec is None and not unknown.is_dense


def test_unknown_revision_is_rejected():
    with pytest.raises(ValueError, match="Unexpected model snapshot revision"):
        model_spec("0" * 40)
