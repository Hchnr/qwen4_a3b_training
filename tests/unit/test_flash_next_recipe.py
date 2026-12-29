from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.recipe import _configure_architecture, _validate_flash_next_architecture


def flash_model():
    builder = type("Qwen4ExpVLModelBuilder", (), {})
    transformer = SimpleNamespace(
        num_layers=48, hidden_size=2560, num_attention_heads=24, num_query_groups=2,
        kv_channels=256, num_moe_experts=512, moe_router_topk=10,
        moe_ffn_hidden_size=640, moe_shared_expert_intermediate_size=640,
        mhc_num_residual_streams=4, mhc_gated_residual_rank=320, mhc_variant="gated_residual",
        enable_mhc_connections=False, ple_layer_ids=[2], qsa_indexer_n_heads=4,
        qsa_indexer_kv_heads=1, qsa_indexer_head_dim=128, qsa_indexer_budget=2048,
        qsa_indexer_compress_ratio=4, mtp_num_layers=None,
        linear_attention_freq=[1, 1, 1, 0] * 12, mrope_section=[11, 11, 10],
    )
    return SimpleNamespace(transformer=transformer, get_builder_cls=lambda: builder,
                           vision_config={"depth": 27}, vocab_size=248320,
                           share_embeddings_and_output_weights=False, pre_wrap_hooks=[])


def test_flash_next_validates_pinned_layout_and_remains_fail_closed():
    model = flash_model()
    _validate_flash_next_architecture(model)
    settings = load_run_settings(Path(__file__).resolve().parents[2] / "configs/run/flash_next_16gpu_2k.toml")
    with pytest.raises(NotImplementedError, match="MTP, QSA indexer loss"):
        _configure_architecture(model, settings)
    assert model.pre_wrap_hooks == []


@pytest.mark.parametrize("name,value", [
    ("num_layers", 40), ("num_moe_experts", 256), ("moe_router_topk", 8),
    ("mhc_num_residual_streams", 1), ("ple_layer_ids", [1]), ("qsa_indexer_budget", 512),
    ("linear_attention_freq", [1, 1, 0, 1] * 12), ("mtp_num_layers", 1),
])
def test_flash_next_rejects_wrong_architecture(name, value):
    model = flash_model()
    setattr(model.transformer, name, value)
    with pytest.raises(ValueError, match="unexpected Flash-Next architecture"):
        _validate_flash_next_architecture(model)


def test_flash_next_accepts_equivalent_integer_frequency():
    model = flash_model()
    model.transformer.linear_attention_freq = 4
    _validate_flash_next_architecture(model)
