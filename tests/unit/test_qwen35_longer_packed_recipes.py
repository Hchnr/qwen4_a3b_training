"""Validation for longer fixed packs with genuine DP8 whole-pack routing."""
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "run"


@pytest.mark.parametrize("length,gbs,retained", [(24576, 24, 12), (24576, 24, 16), (32256, 16, 4), (32256, 16, 8)])
def test_longer_pack_recipe_preserves_full_data_and_parallelism(length, gbs, retained):
    name = f"qwen35_bf16_{length}_g{gbs}_flashqla_lrope_visionstack_ffn{retained}_probe8.toml"
    cfg = load_run_settings(CONFIGS / name)
    assert (cfg.sft.sequence_length, cfg.sft.pack_token_budget) == (length, length)
    assert cfg.sft.packing and cfg.sft.fixed_length_padding
    assert cfg.sft.max_sequence_length == 2048  # Per-example limit, unchanged.
    assert cfg.data.mode == "fixed" and cfg.data.balance_fixed_packs and cfg.data.fetch_cache
    assert cfg.data.precompute_mrope and cfg.data.host_vision_grid and cfg.data.host_vision_frame_offsets
    assert cfg.train.micro_batch_size == 1 and cfg.train.global_batch_size == gbs
    assert cfg.ordinary_dp_size(8) == 8 and cfg.gradient_accumulation(8) == gbs // 8
    assert cfg.parallel.torch_fsdp2 and (cfg.parallel.tp, cfg.parallel.pp, cfg.parallel.cp) == (1, 1, 1)
    assert cfg.model.is_qwen35 and not cfg.model.text_only and cfg.model.trainable == "all"
    assert cfg.train.precision == "bf16" and cfg.train.fp8 is None and not cfg.train.optimizer_cpu_offload
    assert cfg.train.compile and cfg.train.compile_static and cfg.train.compile_vision
    assert cfg.train.gdn_flashqla and cfg.train.packed_gdn_cuda_conv
    assert cfg.train.decoder_retain_mlp_layers == retained
    assert cfg.train.decoder_retain_mixer_positions == cfg.train.gdn_core_recompute_positions == ()
    assert cfg.train.masked_head_chunk_rows and not cfg.train.supervised_output
