from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings


RUN_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "run"


def test_checkpoint_retention_config_is_opt_in_and_matches_save_cadence(tmp_path):
    path = RUN_CONFIGS / "qwen38_56gpu_dialogue_v15.toml"
    base = load_run_settings(path)
    assert "checkpoint_keep_last" not in base.snapshot_dict()["train"]
    assert "checkpoint_keep_every" not in base.snapshot_dict()["train"]
    policy = tmp_path / "policy.toml"
    policy.write_text(
        f'include = [{json.dumps(str(path))}]\n[train]\n'
        'save_interval = 100\ncheckpoint_keep_last = 3\ncheckpoint_keep_every = 1000\n',
    )
    settings = load_run_settings(policy)
    assert settings.train.checkpoint_keep_last == 3
    assert settings.train.checkpoint_keep_every == 1000
    assert settings.train.save_interval == 100
    with pytest.raises(ValueError, match="multiple of save_interval"):
        replace(settings, train=replace(settings.train, checkpoint_keep_every=999)).validate()


def test_learning_rate_decay_horizon_can_end_before_training():
    base = load_run_settings(RUN_CONFIGS / "qwen38_56gpu_dialogue_v15.toml")
    assert "lr_decay_iters" not in base.snapshot_dict()["train"]
    settings = replace(base, train=replace(base.train, train_iters=2140, lr_decay_iters=1070))
    settings.validate()
    assert settings.snapshot_dict()["train"]["lr_decay_iters"] == 1070
    assert settings.fingerprint != replace(settings, train=replace(settings.train, lr_decay_iters=None)).fingerprint
    for invalid in (settings.train.warmup_iters, 2141, True):
        with pytest.raises(ValueError, match="lr_decay_iters"):
            replace(settings, train=replace(settings.train, lr_decay_iters=invalid)).validate()


def test_qwen35_compact_pack_padding_preset_and_scope():
    stem = "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance"
    base = load_run_settings(RUN_CONFIGS / f"{stem}_validate24.toml")
    compact = load_run_settings(RUN_CONFIGS / f"{stem}_compact_padding.toml")
    assert compact == replace(base, data=replace(base.data, compact_pack_padding=True))
    assert "compact_pack_padding" not in base.snapshot_dict()["data"]
    assert compact.snapshot_dict()["data"]["compact_pack_padding"] is True
    assert compact.fingerprint != base.fingerprint

    compact = replace(compact, data=replace(
        compact.data, balance_fixed_packs=False, host_vision_grid=False, host_vision_frame_offsets=False,
        fixed_device_inputs=False, fixed_device_input_slots=2,
    ))
    for incompatible in (
        replace(compact, data=replace(compact.data, compact_pack_padding=1)),
        replace(compact, parallel=replace(compact.parallel, cp=2)),
        replace(compact, parallel=replace(compact.parallel, torch_fsdp2=False)),
        replace(compact, train=replace(compact.train, precision="fp16")),
        replace(compact, sft=replace(compact.sft, pack_token_budget=None, fixed_length_padding=False)),
    ):
        with pytest.raises(ValueError, match="compact_pack_padding"):
            incompatible.validate()


def test_training_presets_keep_one_dataset_and_compute_ga_from_ordinary_dp():
    debug, coverage, weighted = [load_run_settings(RUN_CONFIGS / name) for name in (
        "debug8.toml", "coverage8.toml", "weighted8.toml",
    )]
    assert [cfg.gradient_accumulation(8) for cfg in (debug, coverage, weighted)] == [1, 1, 3]
    assert all(cfg.model.trainable == "all" and not cfg.model.freeze_ngram_embeddings
               for cfg in (debug, coverage, weighted))
    assert all(cfg.train.activation_recompute and cfg.train.optimizer_cpu_offload
               for cfg in (debug, coverage, weighted))
    assert len({cfg.data.manifest_sha256 for cfg in (debug, coverage, weighted)}) == 1
    assert len({cfg.fingerprint for cfg in (debug, coverage, weighted)}) == 3
    assert weighted.gradient_accumulation(4) == 6
    with pytest.raises(ValueError, match="positive"):
        weighted.gradient_accumulation(0)
    with pytest.raises(ValueError, match="divisible"):
        weighted.gradient_accumulation(16)


def test_full_sft_preset_and_historical_sharded_benchmarks():
    full = load_run_settings(RUN_CONFIGS / "full_sft8.toml")
    assert full.model.trainable == "all" and full.train.compile
    assert full.sft.packing and full.sft.fixed_length_padding
    assert full.sft.sequence_length == 4096
    assert full.train.global_batch_size * full.sft.samples_per_microbatch == 16
    for name in ("benchmark8_megatron_fsdp.toml", "benchmark8_fsdp.toml"):
        historical = load_run_settings(RUN_CONFIGS / name)
        assert historical.model.trainable == "last_block"
        assert not historical.train.optimizer_cpu_offload


def test_qwen4_16gpu_ga16_benchmark():
    settings = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16.toml")
    assert settings.gradient_accumulation(16) == 16
    assert settings.sft.pack_token_budget == 12288 and settings.sft.fixed_length_padding
    assert settings.model.trainable == "all" and settings.train.compile
    assert settings.parallel.ep == 8 and settings.train.torch_fsdp2_hybrid_shard
    assert settings.train.torch_fsdp2_retain_expert_layers == 40
    assert settings.train.torch_fsdp2_accumulate_expert_gradients
    assert settings.train.torch_fsdp2_adam_master_remainders
    assert not settings.train.optimizer_cpu_offload and not settings.train.host_engram


def test_grouped_tensor_is_opt_in_for_qwen4_moe():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16.toml")
    grouped = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16_grouped.toml")
    assert not base.train.moe_use_grouped_tensor
    assert grouped.train.moe_use_grouped_tensor
    assert grouped.fingerprint != base.fingerprint
    local = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16_hc_grouped.toml")
    assert local.train == replace(grouped.train, compile=False, compile_hyper_connections=True)
    dense = load_run_settings(RUN_CONFIGS / "qwen38_8gpu_zero3_tp2.toml")
    for settings, flag in ((dense, True), (base, "true")):
        with pytest.raises(ValueError, match="moe_use_grouped_tensor"):
            replace(settings, train=replace(settings.train, moe_use_grouped_tensor=flag)).validate()


@pytest.mark.parametrize("ga", [32, 64])
def test_qwen4_grouped_accumulation_only_changes_global_batch_size(ga):
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16_hc_grouped.toml")
    larger = load_run_settings(RUN_CONFIGS / f"qwen4_16gpu_torch_fsdp2_hsdp_12k_ga{ga}_hc_grouped.toml")
    assert larger.gradient_accumulation(16) == ga
    assert larger.fingerprint == replace(base, train=replace(base.train, global_batch_size=16 * ga)).fingerprint


@pytest.mark.parametrize("name,ga", [
    ("qwen35_bf16_8192_g64_swiglu_grid_mixers", 8),
    ("qwen35_bf16_16128_g32_balance_grid_resident", 4),
])
def test_qwen35_resident_head_only_changes_output_layer_accumulation(name, ga):
    base = load_run_settings(RUN_CONFIGS / f"{name}.toml")
    candidate = load_run_settings(RUN_CONFIGS / f"{name}_head.toml")
    assert candidate == replace(base, train=replace(base.train, torch_fsdp2_accumulate_output_layer=True))
    assert candidate.gradient_accumulation(8) == ga and base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Output layer accumulation"):
        replace(base, train=replace(base.train, torch_fsdp2_accumulate_output_layer=1)).validate()


def test_masked_head_fsdp_skips_only_backward_weight_gather():
    recipe = "qwen35_bf16_16128_g32_balance_masked_head4096"
    base = load_run_settings(RUN_CONFIGS / f"{recipe}.toml")
    trial = load_run_settings(RUN_CONFIGS / f"{recipe}_skipag.toml")
    assert trial == replace(base, train=replace(base.train, skip_masked_head_backward_unshard=True))
    assert base.fingerprint != trial.fingerprint and trial.gradient_accumulation(8) == 4
    for conflict in ({"masked_head_chunk_rows": 0}, {"skip_masked_head_backward_unshard": 1}):
        with pytest.raises(ValueError, match="skip_masked_head_backward_unshard"):
            replace(trial, train=replace(trial.train, **conflict)).validate()


def test_dp_vocabulary_head_uses_the_same_fixed_pack_recipe():
    base = load_run_settings(
        RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance_validate24.toml"
    )
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_dp_vocabulary_head.toml")
    assert trial == replace(base, train=replace(base.train, dp_vocabulary_head=True,
                                               skip_masked_head_backward_unshard=False))
    assert trial.fingerprint != base.fingerprint and trial.gradient_accumulation(8) == 4
    for conflict in ({"dp_vocabulary_head": 1}, {"masked_head_chunk_rows": 0},
                     {"torch_fsdp2_accumulate_output_layer": True}, {"torch_fsdp2_single_weight_all_gather": True},
                     {"skip_masked_head_backward_unshard": True}):
        with pytest.raises(ValueError, match="dp_vocabulary_head"):
            replace(trial, train=replace(trial.train, **conflict)).validate()


def test_deferred_loss_keeps_the_measured_qwen35_recipe():
    stem = "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance"
    base = load_run_settings(RUN_CONFIGS / f"{stem}_validate24.toml")
    trial = load_run_settings(RUN_CONFIGS / f"{stem}_deferred_loss.toml")
    assert trial == replace(base, train=replace(base.train, defer_masked_loss_validation=True))
    assert base.snapshot_dict()["train"]["defer_masked_loss_validation"] is False
    assert trial.snapshot_dict()["train"]["defer_masked_loss_validation"] is True
    assert base.fingerprint != trial.fingerprint
    for conflict in ({"defer_masked_loss_validation": 1},
                     {"masked_head_chunk_rows": 0, "skip_masked_head_backward_unshard": False}):
        with pytest.raises(ValueError, match="defer_masked_loss_validation"):
            replace(trial, train=replace(trial.train, **conflict)).validate()


def test_flashqla_changes_only_the_recurrence_of_the_measured_qwen35_recipe():
    stem = "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24"
    base = load_run_settings(RUN_CONFIGS / f"{stem}_te_gdn_pack_balance_cuda_conv_remainders_validate24.toml")
    trial = load_run_settings(RUN_CONFIGS / f"{stem}_flashqla_validate24.toml")
    assert trial == replace(base, train=replace(base.train, gdn_flashqla=True))
    assert not base.train.gdn_flashqla
    assert trial.snapshot_dict()["train"]["gdn_flashqla"] is True
    assert base.fingerprint != trial.fingerprint
    for conflict in ({"gdn_flashqla": 1}, {"gdn_kernel_backend": "torch"}):
        with pytest.raises(ValueError, match="gdn_flashqla"):
            replace(trial, train=replace(trial.train, **conflict)).validate()


def test_masked_action58_head_matches_baseline_recipe_and_keeps_full_rows():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_grid_resident.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_masked_head4096.toml")
    assert trial == replace(base, train=replace(base.train, masked_head_chunk_rows=4096))
    assert trial.fingerprint != base.fingerprint and trial.gradient_accumulation(8) == 4
    mix = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_masked_head4096_mix8.toml")
    assert mix == replace(trial, train=replace(trial.train, decoder_retain_mixer_positions=tuple(range(48, 64, 2))))
    for conflict in ({"masked_head_chunk_rows": True}, {"head_ce_chunk_rows": 2048},
                     {"cut_cross_entropy": True}, {"supervised_output": True}):
        with pytest.raises(ValueError, match="masked_head_chunk_rows"):
            replace(trial, train=replace(trial.train, **conflict)).validate()


def test_chunked_full_vocab_head_changes_only_projection_workspace():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_grid_resident.toml")
    chunked = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_chunk_ce2048.toml")
    assert chunked == replace(base, train=replace(base.train, head_ce_chunk_rows=2048))
    assert chunked.fingerprint != base.fingerprint and chunked.gradient_accumulation(8) == 4
    mixers = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_chunk_ce2048_mix8.toml")
    assert mixers == replace(chunked, train=replace(chunked.train, decoder_retain_mixer_positions=tuple(range(48, 64, 2))))
    for unsupported in ({"head_ce_chunk_rows": True}, {"head_ce_chunk_rows": -1}, {"supervised_output": True},
                        {"cut_cross_entropy": True}):
        with pytest.raises(ValueError, match="head_ce_chunk_rows"):
            replace(chunked, train=replace(chunked.train, **unsupported)).validate()


def test_qwen35_retained_ffn_norm_only_changes_replay_of_normalized_fc1_input():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_grid_resident.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_ffn_norm.toml")
    assert trial == replace(base, train=replace(base.train, recompute_retained_ffn_norm=True))
    assert trial.fingerprint != base.fingerprint and trial.train.head_ce_chunk_rows == 0
    mix = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_ffn_norm_mix4.toml")
    assert mix == replace(trial, train=replace(trial.train, decoder_retain_mixer_positions=(56, 58, 60, 62)))
    with pytest.raises(ValueError, match="recompute_retained_ffn_norm"):
        replace(trial, train=replace(trial.train, decoder_retain_mlp_layers=0)).validate()


def test_qwen4_ga16_local_compile_only_changes_compile_scope():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16.toml")
    local = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16_hc.toml")
    expected = replace(base, train=replace(base.train, compile=False, compile_hyper_connections=True))
    assert local.fingerprint == expected.fingerprint


def test_fsdp2_master_remainders_can_keep_fp32_adam_moments():
    settings = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k.toml")
    enabled = replace(settings, train=replace(settings.train, torch_fsdp2_adam_master_remainders=True))
    enabled.validate()
    assert enabled.fingerprint != settings.fingerprint

    enabled_fp32 = replace(enabled, train=replace(enabled.train, torch_fsdp2_bf16_adam_moments=False))
    enabled_fp32.validate()
    assert enabled_fp32.fingerprint != enabled.fingerprint
    core = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_master_remainders.toml")
    assert trial == replace(core, train=replace(core.train, torch_fsdp2_adam_master_remainders=True))
    assert not trial.train.torch_fsdp2_bf16_adam_moments
    assert trial.fingerprint != core.fingerprint


def test_variable_packing_preserves_fixed_count_identity_and_supports_independent_tp_ep_sizes():
    full = load_run_settings(RUN_CONFIGS / "full_sft8.toml")
    legacy_params = asdict(full)
    del legacy_params["train"]["loss_weighting"]
    del legacy_params["train"]["static_packed_qsa"]
    del legacy_params["train"]["balance_dialogue_packs"]
    del legacy_params["train"]["vision_layer_cudagraphs"]
    del legacy_params["train"]["vision_balance_spill_all_gather"]
    del legacy_params["train"]["vision_dp_when_cp"]
    del legacy_params["train"]["packed_gdn_cuda_conv"], legacy_params["train"]["fused_language_absolute_rope"]
    del legacy_params["train"]["torch_fsdp2_copy_engine_all_gather"]
    del legacy_params["train"]["torch_fsdp2_dense_shard_size"]
    del legacy_params["train"]["torch_fsdp2_decoder_slab_all_gather"]
    del legacy_params["train"]["torch_fsdp2_single_weight_all_gather"]
    del legacy_params["train"]["gdn_core_recompute_positions"]
    del legacy_params["train"]["attention_core_recompute_positions"]
    del legacy_params["train"]["reuse_terminal_mixer_output"], legacy_params["train"]["gdn_input_replay_positions"]
    del legacy_params["train"]["dynamo_recompile_limit"], legacy_params["train"]["decoder_retain_mixer_positions"]
    del legacy_params["data"]["flash_context_mode"], legacy_params["data"]["dialogue"]
    for key in ("vision_lr", "adam_beta1", "adam_beta2", "adam_eps", "weight_decay",
                "lr_decay_style", "weight_decay_all_params"):
        del legacy_params["train"][key]
    for key in ("mtp_loss_weight", "qsa_kl_weight", "qsa_query_chunk"):
        del legacy_params["train"][key]
    del legacy_params["train"]["stable_engram_reduction"]
    del legacy_params["train"]["flash_next_eager_layer"]
    del legacy_params["train"]["cpu_optimizer_bucket_bytes"]
    del legacy_params["train"]["cpu_optimizer_pageable_master"]
    del legacy_params["train"]["cpu_optimizer_overlap_transfers"]
    del legacy_params["train"]["flash_streaming_dcp"]
    del legacy_params["data"]["text_path"], legacy_params["data"]["text_sha256"]
    del legacy_params["data"]["balance_fixed_packs"], legacy_params["data"]["pack_segment_alignment"]
    del legacy_params["data"]["compact_pack_padding"]
    del legacy_params["data"]["fixed_pack_reference_dp"]
    del legacy_params["data"]["host_vision_frame_offsets"]
    del legacy_params["data"]["fixed_device_inputs"], legacy_params["data"]["fixed_device_input_slots"]
    del legacy_params["data"]["tp_batch_broadcast"]
    del legacy_params["data"]["precompute_mrope"], legacy_params["data"]["host_vision_grid"], legacy_params["data"]["fetch_cache"]
    del legacy_params["parallel"]["megatron_fsdp_version"]
    del legacy_params["parallel"]["torch_fsdp2"]
    del legacy_params["sft"]["pack_token_budget"]
    del legacy_params["train"]["ddp_bf16_grad_buffer"]
    del legacy_params["train"]["ddp_overlap_communication"]
    del legacy_params["train"]["vision_flash_attention"]
    del legacy_params["train"]["vision_fa3"]
    del legacy_params["train"]["flash_attention_version"]
    del legacy_params["train"]["checkpoint_keep_last"], legacy_params["train"]["checkpoint_keep_every"]
    del legacy_params["train"]["lr_decay_iters"]
    del legacy_params["train"]["vision_balance"], legacy_params["train"]["cache_mlp_fc2_replay"]
    del legacy_params["train"]["te_fused_cross_entropy"]
    del legacy_params["train"]["overlap_cpu_optimizer_d2h_h2d"]
    del legacy_params["train"]["torch_fsdp2_forward_reshard_size"]
    del legacy_params["train"]["torch_fsdp2_hybrid_shard"]
    del legacy_params["train"]["torch_fsdp2_retain_dense_layers"]
    del legacy_params["train"]["torch_fsdp2_accumulate_dense_layers"], legacy_params["train"]["torch_fsdp2_accumulate_output_layer"]
    del legacy_params["train"]["torch_fsdp2_vision_stack"]
    del legacy_params["train"]["torch_fsdp2_accumulate_vision_layers"]
    del legacy_params["train"]["torch_fsdp2_retain_expert_layers"]
    del legacy_params["train"]["torch_fsdp2_accumulate_expert_gradients"]
    del legacy_params["train"]["torch_fsdp2_bf16_adam_moments"]
    del legacy_params["train"]["torch_fsdp2_adam_master_remainders"]
    del legacy_params["train"]["torch_fsdp2_forward_prefetch"], legacy_params["train"]["defer_output_backward_prefetch"]
    del legacy_params["train"]["torch_fsdp2_expert_prefetch"]
    del legacy_params["train"]["prewarm_fsdp2_scalar_collectives"]
    del legacy_params["train"]["torch_fsdp2_engram_count_prefetch"]
    del legacy_params["train"]["optimizer_offload_fraction"]
    del legacy_params["train"]["optimizer_release_cache"]
    del legacy_params["train"]["compile_hyper_connections"]
    del legacy_params["train"]["triton_hc_write"]
    del legacy_params["train"]["joint_hc_projection"]
    del legacy_params["train"]["fused_hc_grad"]
    for key in (
        "cut_cross_entropy", "head_ce_chunk_rows", "masked_head_chunk_rows", "dp_vocabulary_head",
        "defer_masked_loss_validation", "skip_masked_head_backward_unshard", "fused_vision_absolute_rope",
        "fla_grouped_value_heads", "gdn_kernel_backend", "gdn_flashqla", "gdn_norm_fusion", "fused_residual_rmsnorm",
        "compile_vision", "compile_static", "compile_vlm", "compile_vision_units", "fp8", "fp8_recipe", "fp8_param", "torch_fsdp2_keep_params", "torch_fsdp2_vision_units",
    ):
        del legacy_params["train"][key]
    del legacy_params["train"]["supervised_output"]
    del legacy_params["train"]["fused_wgrad"]
    del legacy_params["train"]["moe_use_grouped_tensor"]
    del legacy_params["train"]["replay_moe_tail"]
    del legacy_params["train"]["reuse_dispatch_size"]
    del legacy_params["train"]["reuse_dispatch_handle"]
    del legacy_params["train"]["moe_router_fusion"]
    del legacy_params["train"]["hybridep_indices"]
    del legacy_params["train"]["triton_gdn_output"]
    del legacy_params["train"]["strided_gdn_gate"]
    del legacy_params["train"]["fused_gdn_layout"]
    del legacy_params["train"]["reuse_gdn_state"]
    del legacy_params["train"]["fused_expert_activation"]
    del legacy_params["train"]["host_engram"]
    del legacy_params["train"]["moe_flex_dispatcher"]
    del legacy_params["train"]["hybridep_separate_permute"]
    del legacy_params["train"]["overlap_shared_expert"]
    del legacy_params["train"]["overlap_expert_wgrad"]
    del legacy_params["train"]["packed_gdn_metadata"]
    del legacy_params["train"]["fused_gdn_input"]
    del legacy_params["train"]["vision_recompute_layers"], legacy_params["train"]["decoder_recompute_layers"]
    del legacy_params["train"]["vision_recompute_group_size"]
    del legacy_params["train"]["decoder_retain_mlp_layers"], legacy_params["train"]["decoder_retain_mlp_positions"]
    del legacy_params["train"]["recompute_retained_swiglu"], legacy_params["train"]["recompute_retained_ffn_norm"]
    del legacy_params["train"]["decoder_recompute_gdn_only"]
    del legacy_params["train"]["decoder_recompute_group_size"]
    legacy_hash = hashlib.sha256(json.dumps(legacy_params, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert full.fingerprint == legacy_hash
    settings = replace(full, sft=replace(full.sft, pack_token_budget=6144), parallel=replace(full.parallel, tp=2))
    settings.validate()
    assert settings.sft.sequence_length == 6144 and settings.sft.max_sequence_length == 2048
    assert settings.sft.samples_per_microbatch is None
    assert settings.ordinary_dp_size(8) == 4 and settings.gradient_accumulation(4) == 2
    assert settings.fingerprint != full.fingerprint
    assert replace(settings, data=replace(settings.data, tp_batch_broadcast=True)).fingerprint == settings.fingerprint
    with pytest.raises(ValueError, match="multiple of both"):
        settings.ordinary_dp_size(4)
    with pytest.raises(ValueError, match="divisible by TP"):
        replace(settings, sft=replace(settings.sft, pack_token_budget=6143)).validate()
    with pytest.raises(ValueError, match="pack_token_budget"):
        replace(settings, sft=replace(settings.sft, fixed_length_padding=False)).validate()


def test_full_training_strategy_presets_share_the_large_pack_budget():
    tensor = load_run_settings(RUN_CONFIGS / "full_sft8_tp_ep.toml")
    sharded = load_run_settings(RUN_CONFIGS / "full_sft8_megatron_fsdp_ep.toml")
    assert tensor.sft == sharded.sft and tensor.sft.sequence_length == 8192
    assert tensor.ordinary_dp_size(8) == 4 and sharded.ordinary_dp_size(8) == 8
    assert tensor.parallel.ep == sharded.parallel.ep == 8
    assert tensor.train.optimizer_cpu_offload and sharded.train.optimizer_cpu_offload
    assert not tensor.train.compile and not sharded.train.compile
    replace(tensor, train=replace(tensor.train, overlap_cpu_optimizer_d2h_h2d=True)).validate()
    with pytest.raises(ValueError, match="native hybrid optimizer"):
        replace(sharded, train=replace(sharded.train, overlap_cpu_optimizer_d2h_h2d=True)).validate()
    fused = replace(sharded, train=replace(sharded.train, te_fused_cross_entropy=True))
    fused.validate()
    assert fused.fingerprint != sharded.fingerprint
    with pytest.raises(ValueError, match="te_fused_cross_entropy"):
        replace(sharded, train=replace(sharded.train, te_fused_cross_entropy=1)).validate()
    with pytest.raises(ValueError, match="CPU AdamW shard adapter"):
        replace(sharded, train=replace(sharded.train, optimizer_cpu_offload=False)).validate()
    with pytest.raises(ValueError, match="singleton expert data parallel"):
        sharded.ordinary_dp_size(16)


def test_world_engram_can_share_moe_experts_across_node_local_groups():
    world = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_zero3_ep8_world_engram.toml")
    ep = replace(world, model=replace(world.model, ple_embedding_sharding="ep"))
    assert world.parallel.ep == 8
    assert world.ordinary_dp_size(8) == 8
    assert world.ordinary_dp_size(16) == 16
    assert world.ordinary_dp_size(32) == 32
    assert world.gradient_accumulation(world.ordinary_dp_size(16)) == 8
    assert world.fingerprint != ep.fingerprint
    with pytest.raises(ValueError, match="multiple of both"):
        world.ordinary_dp_size(12)
    with pytest.raises(ValueError, match="singleton expert data parallel"):
        ep.ordinary_dp_size(16)


@pytest.mark.parametrize(("section", "changes"), [
    ("parallel", {"megatron_fsdp": False}),
    ("parallel", {"megatron_fsdp_version": 1}),
    ("train", {"optimizer_cpu_offload": False}),
    ("model", {"trainable": "last_block", "freeze_ngram_embeddings": True}),
])
def test_world_engram_requires_native_fsdp_cpu_owners(section, changes):
    settings = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_zero3_ep8_world_engram.toml")
    invalid = replace(settings, **{section: replace(getattr(settings, section), **changes)})
    with pytest.raises(ValueError, match="WORLD Engram"):
        invalid.validate()


def test_native_hybrid_optimizer_can_keep_a_fraction_of_its_shards_on_gpu(tmp_path):
    path = tmp_path / "hybrid.toml"
    baseline_path = RUN_CONFIGS / "full_sft8_tp_ep_long.toml"
    baseline = load_run_settings(baseline_path)
    path.write_text(f'include = ["{baseline_path}"]\n\n[train]\noptimizer_offload_fraction = 0.9\n')
    settings = load_run_settings(path)
    assert baseline.train.optimizer_offload_fraction == 1.0
    assert settings.train.optimizer_offload_fraction == 0.9
    assert settings.fingerprint != baseline.fingerprint

    sharded = load_run_settings(RUN_CONFIGS / "full_sft8_megatron_fsdp_ep_long.toml")
    with pytest.raises(ValueError, match="native hybrid optimizer"):
        replace(sharded, train=replace(sharded.train, optimizer_offload_fraction=0.9)).validate()
    with pytest.raises(ValueError, match="native hybrid optimizer"):
        replace(settings, train=replace(settings.train, optimizer_cpu_offload=False)).validate()


@pytest.mark.parametrize("fraction", [0, -0.1, 1.1, True, float("nan"), "0.9"])
def test_optimizer_offload_fraction_has_a_finite_positive_numeric_budget(fraction):
    settings = load_run_settings(RUN_CONFIGS / "full_sft8_tp_ep_long.toml")
    with pytest.raises(ValueError, match="optimizer_offload_fraction"):
        replace(settings, train=replace(settings.train, optimizer_offload_fraction=fraction)).validate()


@pytest.mark.parametrize(
    ("name", "tp", "budget", "dp", "accumulation", "offload", "fsdp", "version", "torch_fsdp2"),
    [
        ("qwen35_8gpu.toml", 1, 8192, 8, 1, True, False, 2, False),
        ("qwen35_8gpu_tp2.toml", 2, 16384, 4, 2, True, False, 2, False),
        ("qwen35_8gpu_tp4.toml", 4, 32768, 2, 4, True, False, 2, False),
        ("qwen35_8gpu_tp8.toml", 8, 65536, 1, 8, True, False, 2, False),
        ("qwen35_8gpu_zero3.toml", 1, 32768, 8, 1, True, True, 2, False),
        ("qwen35_8gpu_zero3_tp2.toml", 2, 16384, 4, 1, False, True, 1, False),
        ("qwen35_8gpu_zero3_tp4.toml", 4, 32768, 2, 1, False, True, 1, False),
        ("qwen35_8gpu_torch_fsdp2.toml", 1, 16384, 8, 1, False, False, 2, True),
    ],
)
def test_qwen35_eight_gpu_presets(name, tp, budget, dp, accumulation, offload, fsdp, version, torch_fsdp2):
    settings = load_run_settings(RUN_CONFIGS / name)
    assert settings.model.is_qwen35 and settings.model.is_dense and not settings.model.is_qwen38
    assert settings.model.trainable == "all"
    assert (settings.parallel.tp, settings.parallel.ep, settings.parallel.pp) == (tp, 1, 1)
    assert settings.parallel.megatron_fsdp is fsdp
    assert settings.parallel.megatron_fsdp_version == version
    assert settings.parallel.torch_fsdp2 is torch_fsdp2
    assert settings.ordinary_dp_size(8) == dp
    assert settings.gradient_accumulation(dp) == accumulation
    assert settings.sft.packing and settings.sft.fixed_length_padding
    assert settings.sft.sequence_length == budget
    assert settings.train.activation_recompute and settings.train.te_fused_cross_entropy
    assert settings.train.optimizer_cpu_offload is offload
    assert settings.data.tp_batch_broadcast is (tp > 1)
    assert settings.data.physical_workers >= 8


@pytest.mark.parametrize(
    ("name", "tp", "budget", "offload", "overlap", "gbs", "accumulation"),
    [
        ("qwen35_8gpu_ddp_gpuopt.toml", 1, 16384, False, False, 8, 1),
        ("qwen35_8gpu_tp2_gpuopt.toml", 2, 16384, False, False, 8, 2),
        ("qwen35_8gpu_tp4_gpuopt.toml", 4, 32768, False, False, 8, 4),
        ("qwen35_8gpu_tp8_gpuopt.toml", 8, 65536, False, False, 8, 8),
        ("qwen35_8gpu_tp4_cpu_overlap.toml", 4, 32768, True, True, 8, 4),
        ("qwen35_8gpu_tp4_gpuopt_gb32.toml", 4, 32768, False, False, 32, 16),
    ],
)
def test_qwen35_performance_candidates(name, tp, budget, offload, overlap, gbs, accumulation):
    settings = load_run_settings(RUN_CONFIGS / name)
    assert settings.model.is_qwen35 and settings.model.is_dense
    assert settings.parallel.tp == tp and settings.parallel.ep == 1
    assert not settings.parallel.megatron_fsdp and not settings.parallel.torch_fsdp2
    assert settings.sft.sequence_length == budget
    assert settings.train.global_batch_size == gbs
    assert settings.train.optimizer_cpu_offload is offload
    assert settings.train.overlap_cpu_optimizer_d2h_h2d is overlap
    dp = 8 // tp
    assert settings.ordinary_dp_size(8) == dp
    assert settings.gradient_accumulation(dp) == accumulation
    assert settings.train.activation_recompute and settings.train.te_fused_cross_entropy


def test_qwen35_rejects_qwen4_only_training_features():
    settings = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_zero3_tp2.toml")
    for changes, match in (
        ({"torch_fsdp2_hybrid_shard": True}, "Hybrid sharding"),
        ({"moe_use_grouped_tensor": True}, "moe_use_grouped_tensor"),
    ):
        invalid = replace(settings, train=replace(settings.train, **changes))
        with pytest.raises(ValueError, match=match):
            invalid.validate()


def test_qwen35_host_mrope_only_changes_position_transport():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_b32k_g16_cacheoff.toml")
    host = load_run_settings(RUN_CONFIGS / "qwen35_bf16_b32k_g16_host_mrope.toml")
    assert host == replace(base, data=replace(base.data, precompute_mrope=True))
    assert host.fingerprint == base.fingerprint and not host.data.fetch_cache


def test_qwen35_static_vision_balance_keeps_collectives_outside_compile():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_gva_static_vision_units.toml")
    balance = load_run_settings(RUN_CONFIGS / "qwen35_bf16_gva_static_units_balance.toml")
    retain = load_run_settings(RUN_CONFIGS / "qwen35_bf16_gva_static_units_balance_vr0.toml")
    assert balance == replace(base, train=replace(base.train, vision_balance=True))
    assert retain == replace(balance, train=replace(balance.train, vision_recompute_layers=0))
    for name in ("qwen35_bf16_gva_static_vision.toml", "qwen35_bf16_gva_static_vlm.toml"):
        cfg = load_run_settings(RUN_CONFIGS / name)
        with pytest.raises(ValueError, match="vision_balance"):
            replace(cfg, train=replace(cfg.train, vision_balance=True)).validate()


def test_qwen35_spill_all_gather_reuses_balanced_core18_recipe():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core18.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core18_spill_ag.toml")
    assert trial == replace(base, train=replace(base.train, vision_balance_spill_all_gather=True))
    assert trial.train.vision_balance and trial.gradient_accumulation(8) == 4
    assert "vision_balance_spill_all_gather" not in base.snapshot_dict()["train"]
    for invalid in (replace(trial.train, vision_balance=False), replace(trial.train, vision_balance_spill_all_gather=1)):
        with pytest.raises(ValueError, match="vision_balance_spill_all_gather"):
            replace(trial, train=invalid).validate()


def test_qwen35_host_vision_grid_changes_only_geometry_transport():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_b32k_g16_cacheoff.toml")
    host = load_run_settings(RUN_CONFIGS / "qwen35_bf16_b32k_g16_host_vision_grid.toml")
    assert host == replace(base, data=replace(base.data, host_vision_grid=True))
    assert host.fingerprint == base.fingerprint and not host.data.fetch_cache


def test_host_geometry_with_compiled_vision_blocks():
    cfg = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_host_grid.toml")
    assert cfg.train.compile_vision_units and cfg.data.host_vision_grid
    for name in ("qwen35_bf16_gva_static_vision.toml", "qwen35_bf16_gva_static_vlm.toml"):
        whole = load_run_settings(RUN_CONFIGS / name)
        with pytest.raises(ValueError, match="host_vision_grid"):
            replace(whole, data=replace(whole.data, host_vision_grid=True)).validate()


def test_qwen35_architecture_gating_rejects_wrong_shapes():
    from types import SimpleNamespace

    from qwen_sft.megatron.recipe import _configure_architecture

    builder = type("Qwen35VLModelBuilder", (), {})
    model = SimpleNamespace(
        vision_config=object(), vocab_size=248_320, freeze_language_model=False,
        freeze_vision_model=False, freeze_vision_projection=False,
        hybrid_layer_pattern="G-G-G-*-",
        transformer=SimpleNamespace(
            mrope_section=[11, 11, 10], num_moe_experts=None, num_layers=64,
            hidden_size=4096, num_attention_heads=16, num_query_groups=4, mtp_num_layers=1,
        ),
        get_builder_cls=lambda: builder,
    )
    settings = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_tp4.toml")
    _configure_architecture(model, settings)
    assert model.hybrid_layer_pattern == "G-G-G-*-" and model.transformer.mtp_num_layers is None
    assert model.transformer.recompute_granularity == "full"
    assert (model.transformer.recompute_method, model.transformer.recompute_num_layers) == ("uniform", 1)
    partial = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse_rc60.toml")
    _configure_architecture(model, partial)
    assert (model.transformer.recompute_method, model.transformer.recompute_num_layers) == ("block", 60)
    assert (model.vision_recompute_method, model.vision_recompute_num_layers) == ("uniform", 1)
    no_decoder_replay = replace(partial, train=replace(partial.train, decoder_recompute_layers=0))
    no_decoder_replay.validate()
    _configure_architecture(model, no_decoder_replay)
    assert model.transformer.recompute_granularity is None and model.vision_recompute_granularity == "full"
    for invalid in (65, True):
        with pytest.raises(ValueError, match="decoder_recompute_layers"):
            replace(partial, train=replace(partial.train, decoder_recompute_layers=invalid)).validate()
    selective = replace(settings, train=replace(settings.train, decoder_recompute_gdn_only=True),
                        parallel=replace(settings.parallel, tp=1, torch_fsdp2=True))
    _configure_architecture(model, selective)
    assert model.transformer.recompute_granularity == "selective" and model.transformer.recompute_modules == ["gdn"]
    assert model.transformer.recompute_method is None and model.transformer.recompute_num_layers is None
    assert (model.vision_recompute_granularity, model.vision_recompute_method, model.vision_recompute_num_layers) == (
        "full", "uniform", 1,
    )
    wrong = SimpleNamespace(
        **{**vars(model), "transformer": SimpleNamespace(
            **{**vars(model.transformer), "hidden_size": 5120}
        )}
    )
    with pytest.raises(ValueError, match="pinned Qwen3.5-9B"):
        _configure_architecture(wrong, settings)


@pytest.mark.parametrize(
    ("tp", "dp", "sequence_length"),
    [(2, 4, 6144), (4, 2, 16384)],
)
def test_qwen38_tensor_parallel_megatron_zero3_uses_v1(tp, dp, sequence_length):
    settings = load_run_settings(RUN_CONFIGS / f"qwen38_8gpu_zero3_tp{tp}.toml")
    assert settings.model.is_qwen38 and settings.model.trainable == "all"
    assert settings.parallel.megatron_fsdp and settings.parallel.megatron_fsdp_version == 1
    assert (settings.parallel.tp, settings.parallel.ep, settings.ordinary_dp_size(8)) == (tp, 1, dp)
    assert settings.sft.packing and settings.sft.fixed_length_padding
    assert settings.sft.sequence_length == sequence_length
    assert settings.data.tp_batch_broadcast and settings.train.activation_recompute
    assert settings.train.te_fused_cross_entropy and not settings.train.optimizer_cpu_offload
    replace(settings, train=replace(settings.train, compile=True)).validate()
    with pytest.raises(ValueError, match="v2 requires TP=1"):
        replace(settings, parallel=replace(settings.parallel, megatron_fsdp_version=2)).validate()
    with pytest.raises(ValueError, match="native device optimizer"):
        replace(settings, train=replace(settings.train, optimizer_cpu_offload=True)).validate()


@pytest.mark.parametrize(("tp", "dp", "accumulation"), [(4, 2, 4), (8, 1, 8)])
def test_wider_tensor_parallel_groups_keep_ep8_on_eight_ranks(tp, dp, accumulation):
    preset = load_run_settings(RUN_CONFIGS / "full_sft8_tp_ep_long.toml")
    settings = replace(preset, parallel=replace(preset.parallel, tp=tp))
    settings.validate()
    assert settings.parallel.ep == 8
    assert settings.ordinary_dp_size(8) == dp
    assert settings.gradient_accumulation(dp) == accumulation
    with pytest.raises(ValueError, match="divisible by TP"):
        replace(settings, sft=replace(settings.sft, pack_token_budget=28673)).validate()


@pytest.mark.parametrize(("name", "budget", "prefetch", "dp"), [
    ("full_sft8_megatron_fsdp_ep_long.toml", 20480, 32, 8),
    ("full_sft8_tp_ep_long.toml", 28672, 64, 4),
    ("full_sft8_tp4_ep_long.toml", 61440, 128, 2),
    ("full_sft8_tp8_ep_long.toml", 110592, 128, 1),
])
def test_long_pack_presets_use_validated_lengths_and_fused_cross_entropy(name, budget, prefetch, dp):
    settings = load_run_settings(RUN_CONFIGS / name)
    assert settings.sft.sequence_length == budget and settings.sft.max_sequence_length == 2048
    assert settings.sft.packing and settings.sft.fixed_length_padding
    assert settings.ordinary_dp_size(8) == dp
    assert settings.data.physical_workers == 4 and settings.data.prefetch_limit == prefetch
    assert settings.train.te_fused_cross_entropy


def test_qwen4_perf_preset_keeps_the_long_pack_workload_and_optimizer():
    baseline = load_run_settings(RUN_CONFIGS / "full_sft8_tp_ep_long.toml")
    perf = load_run_settings(RUN_CONFIGS / "qwen4_8gpu_perf.toml")
    assert perf == replace(
        baseline, data=replace(baseline.data, tp_batch_broadcast=True, precompute_mrope=True),
        train=replace(baseline.train, supervised_output=True, packed_gdn_metadata=True),
    )


def test_qwen4_hybridep_49k_preset_scales_input_prefetch_with_gradient_accumulation():
    preset = load_run_settings(RUN_CONFIGS / "qwen4_8gpu_hybridep_49k.toml")
    assert (preset.parallel.tp, preset.parallel.ep) == (2, 8)
    assert preset.gradient_accumulation(preset.ordinary_dp_size(8)) == 8
    assert preset.sft.fixed_length_padding and preset.sft.sequence_length == 49152
    assert (preset.data.physical_workers, preset.data.prefetch_limit) == (12, 256)
    assert preset.train.moe_flex_dispatcher == "hybridep" and preset.train.host_engram


def test_qwen4_supervised_output_requires_packing():
    preset = load_run_settings(RUN_CONFIGS / "full_sft8_tp_ep_long.toml")
    compact = replace(preset, train=replace(preset.train, supervised_output=True))
    compact.validate()
    assert compact.fingerprint != preset.fingerprint
    with pytest.raises(ValueError, match="requires packed training"):
        replace(compact, sft=replace(compact.sft, packing=False, pack_token_budget=None)).validate()


def test_ddp_bf16_grad_buffer_requires_native_dp():
    preset = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_bf16_ddp_16k.toml")
    assert preset.train.ddp_bf16_grad_buffer and not preset.train.optimizer_cpu_offload
    assert preset.parallel.tp == 1 and not preset.parallel.torch_fsdp2
    with pytest.raises(ValueError, match="ddp_bf16_grad_buffer"):
        replace(preset, parallel=replace(preset.parallel, torch_fsdp2=True)).validate()


def test_dense_supervised_output_preset():
    preset = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_bf16_supervised_output.toml")
    assert preset.model.is_qwen35 and preset.train.supervised_output
    assert preset.parallel.tp == 1 and preset.train.fp8 is None
    with pytest.raises(ValueError, match="Dense supervised_output"):
        replace(preset, train=replace(preset.train, fp8="e4m3")).validate()


@pytest.mark.parametrize("backend", ["ncclep", "deepep", "hybridep"])
def test_qwen4_flex_requires_expert_parallelism(backend):
    preset = load_run_settings(RUN_CONFIGS / "qwen4_8gpu_perf.toml")
    flex = replace(preset, train=replace(preset.train, moe_flex_dispatcher=backend))
    flex.validate()
    assert flex.fingerprint != preset.fingerprint
    with pytest.raises(ValueError, match="expert parallelism"):
        replace(flex, parallel=replace(flex.parallel, ep=1)).validate()


def test_qwen4_fused_wgrad_requires_native_ddp_gradient_buffers():
    tensor = load_run_settings(RUN_CONFIGS / "qwen4_8gpu_perf.toml")
    sharded = load_run_settings(RUN_CONFIGS / "full_sft8_megatron_fsdp_ep_long.toml")
    fused = replace(tensor, train=replace(tensor.train, fused_wgrad=True))
    fused.validate()
    assert fused.fingerprint != tensor.fingerprint
    with pytest.raises(ValueError, match="native DDP gradient buffers"):
        replace(sharded, train=replace(sharded.train, fused_wgrad=True)).validate()


def test_qwen4_shared_expert_overlap_preserves_baseline_identity():
    baseline = load_run_settings(RUN_CONFIGS / "qwen4_8gpu_perf.toml")
    overlap = replace(baseline, train=replace(baseline.train, overlap_shared_expert=True))
    overlap.validate()
    assert overlap.fingerprint != baseline.fingerprint
    with pytest.raises(ValueError, match="Shared-expert overlap requires Qwen4 expert parallelism"):
        replace(overlap, parallel=replace(overlap.parallel, ep=1)).validate()


def test_pack_balancing_requires_the_pinned_qwen4_schedule():
    base = load_run_settings(RUN_CONFIGS / "qwen4_128gpu_dialogue_balanced_3ep.toml")
    assert "balance_dialogue_packs" not in base.snapshot_dict()["train"]
    enabled = replace(base, train=replace(base.train, balance_dialogue_packs=True))
    enabled.validate()
    assert enabled.fingerprint != base.fingerprint
    changed = replace(base.data.dialogue, plan_sha256="0" * 64)
    with pytest.raises(ValueError, match="Pack balancing"):
        replace(enabled, data=replace(base.data, dialogue=changed)).validate()
    with pytest.raises(ValueError, match="Pack balancing"):
        replace(enabled, train=replace(enabled.train, loss_weighting="token")).validate()


def test_qwen4_expert_prefetch_is_opt_in():
    base = load_run_settings(RUN_CONFIGS / "qwen4_128gpu_dialogue_balanced_3ep.toml")
    assert "torch_fsdp2_expert_prefetch" not in base.snapshot_dict()["train"]
    enabled = replace(base, train=replace(base.train, torch_fsdp2_expert_prefetch=True))
    enabled.validate()
    assert enabled.fingerprint != base.fingerprint
    with pytest.raises(ValueError, match="Expert prefetch"):
        replace(base, train=replace(base.train, torch_fsdp2_expert_prefetch=1)).validate()
    dense = load_run_settings(RUN_CONFIGS / "qwen38_56gpu_dialogue_v15.toml")
    with pytest.raises(ValueError, match="Expert prefetch"):
        replace(dense, train=replace(dense.train, torch_fsdp2_expert_prefetch=True)).validate()


def test_qwen4_torch_fsdp2_requires_compiled_gpu_training():
    baseline = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_zero3_ep8_world_engram.toml")
    compiled = replace(
        baseline,
        parallel=replace(baseline.parallel, megatron_fsdp=False, torch_fsdp2=True),
        train=replace(baseline.train, optimizer_cpu_offload=False, compile=True),
    )
    compiled.validate()
    assert compiled.ordinary_dp_size(16) == 16
    replace(compiled, train=replace(compiled.train, overlap_shared_expert=True)).validate()
    with pytest.raises(ValueError, match="fixed-length compile"):
        replace(compiled, train=replace(compiled.train, compile=False)).validate()
    local_compile = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_hc.toml")
    assert not local_compile.train.compile
    assert local_compile.train.compile_hyper_connections
    assert local_compile.ordinary_dp_size(16) == 16
    prefetch = replace(compiled, train=replace(compiled.train, torch_fsdp2_engram_count_prefetch=True))
    prefetch.validate()
    assert prefetch.fingerprint != compiled.fingerprint
    with pytest.raises(ValueError, match="native optimizer shards"):
        replace(compiled, train=replace(compiled.train, optimizer_cpu_offload=True)).validate()
    local_reshard = replace(compiled, train=replace(compiled.train, torch_fsdp2_forward_reshard_size=8))
    local_reshard.validate()
    assert local_reshard.ordinary_dp_size(16) == 16
    assert local_reshard.fingerprint != compiled.fingerprint
    with pytest.raises(ValueError, match="must divide ordinary DP size"):
        replace(local_reshard, train=replace(local_reshard.train, torch_fsdp2_forward_reshard_size=6)).ordinary_dp_size(16)
    hybrid = replace(compiled, train=replace(compiled.train, torch_fsdp2_hybrid_shard=True))
    hybrid.validate()
    assert hybrid.fingerprint != compiled.fingerprint
    retain_experts = replace(compiled, train=replace(compiled.train, torch_fsdp2_retain_expert_layers=8))
    retain_experts.validate()
    assert retain_experts.fingerprint != compiled.fingerprint


def test_qwen4_host_engram_keeps_one_optimizer_owner_per_expert_shard():
    preset = load_run_settings(RUN_CONFIGS / "qwen4_8gpu_perf.toml")
    host = replace(preset, train=replace(preset.train, host_engram=True))
    host.validate()
    assert host.ordinary_dp_size(8) == 4
    with pytest.raises(ValueError, match="singleton expert data parallel"):
        host.ordinary_dp_size(16)
    with pytest.raises(ValueError, match="CPU AdamW"):
        replace(host, train=replace(host.train, optimizer_cpu_offload=False)).validate()


def test_qwen4_fsdp_host_engram_supports_ep_and_world_owners():
    world = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_zero3_ep8_world_engram.toml")
    host_world = replace(world, train=replace(world.train, host_engram=True))
    host_world.validate()
    assert host_world.ordinary_dp_size(16) == 16
    assert host_world.fingerprint != world.fingerprint

    host_ep = replace(host_world, model=replace(host_world.model, ple_embedding_sharding="ep"))
    host_ep.validate()
    assert host_ep.ordinary_dp_size(8) == 8
    with pytest.raises(ValueError, match="singleton expert data parallel"):
        host_ep.ordinary_dp_size(16)
    legacy = replace(host_ep, parallel=replace(host_ep.parallel, megatron_fsdp_version=1))
    with pytest.raises(ValueError, match="host_engram.*FSDP v2"):
        legacy.validate()


@pytest.mark.parametrize("workers, depth", [(0, 8), (4, 0)])
def test_workers_and_global_prefetch_budget_must_be_enabled_together(workers, depth):
    settings = load_run_settings(RUN_CONFIGS / "benchmark8_fsdp.toml")
    assert (settings.data.physical_workers, settings.data.prefetch_limit) == (4, 8)
    settings = replace(settings, data=replace(settings.data, physical_workers=workers, prefetch_limit=depth))
    with pytest.raises(ValueError, match="both physical_workers and prefetch_limit"):
        settings.validate()


@pytest.mark.parametrize("interval", [-1, True, 0.5])
def test_router_metrics_interval_requires_a_nonnegative_integer(interval):
    settings = load_run_settings(RUN_CONFIGS / "weighted8.toml")
    assert settings.train.router_metrics_interval == 0
    settings = replace(settings, train=replace(settings.train, router_metrics_interval=interval))
    with pytest.raises(ValueError, match="router_metrics_interval"):
        settings.validate()


def test_last_block_freeze_preserves_native_frozen_parameters():
    torch = pytest.importorskip("torch")
    from qwen_sft.megatron.recipe import keep_last_block

    nn = torch.nn
    model = nn.Module()
    model.vision_model = nn.Linear(2, 2)
    model.language_model = nn.Module()
    model.language_model.output_layer = nn.Linear(2, 2)
    decoder = model.language_model.decoder = nn.Module()
    decoder.final_norm = nn.LayerNorm(2)
    decoder.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(40))
    block = decoder.layers[-1]
    block.layer_number = 40
    block.indexer = nn.Linear(2, 2)
    block.bias.requires_grad_(False)
    keep_last_block([model])

    assert {name for name, param in model.named_parameters() if param.requires_grad} == {
        "language_model.decoder.layers.39.weight",
        "language_model.decoder.final_norm.weight",
        "language_model.decoder.final_norm.bias",
    }


def test_dense_residency_requires_hybrid_decoder():
    settings = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_hc.toml")
    for count in (1, 40):
        config = replace(settings, train=replace(settings.train, torch_fsdp2_retain_dense_layers=count))
        config.validate()
        assert config.fingerprint != settings.fingerprint
    for count, hybrid in ((True, True), (-1, True), (41, True), (1, False)):
        train = replace(settings.train, torch_fsdp2_retain_dense_layers=count, torch_fsdp2_hybrid_shard=hybrid)
        with pytest.raises(ValueError, match="Dense residency"):
            replace(settings, train=train).validate()


def test_hybridep_separate_permute_is_opt_in():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_hc.toml")
    assert not base.train.hybridep_separate_permute
    train = replace(base.train, hybridep_separate_permute=True)
    separate = replace(base, train=train)
    separate.validate()
    assert separate.fingerprint != base.fingerprint
    for invalid in (replace(train, moe_flex_dispatcher="deepep"), replace(train, hybridep_separate_permute=1)):
        with pytest.raises(ValueError, match="Separate permutation"):
            replace(base, train=invalid).validate()


def test_fused_router_only_changes_the_route_implementation():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_tail.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_router.toml")
    assert candidate == replace(base, train=replace(base.train, moe_router_fusion=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Fused router"):
        replace(candidate, train=replace(candidate.train, moe_router_fusion=1)).validate()


def test_hybridep_indices_require_fused_router():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_router.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_indices.toml")
    assert candidate == replace(base, train=replace(base.train, hybridep_indices=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="HybridEP indices"):
        replace(candidate, train=replace(candidate.train, moe_router_fusion=False)).validate()


def test_packed_gdn_output():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_router.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_gdn.toml")
    assert candidate == replace(base, train=replace(base.train, triton_gdn_output=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Triton GDN output"):
        replace(candidate, train=replace(candidate.train, triton_gdn_output=1)).validate()


def test_gdn_indices_combination():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_gdn.toml")
    combo = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_gdn_indices.toml")
    assert combo == replace(base, train=replace(base.train, hybridep_indices=True))


def test_gdn_state_reuse():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_gdn.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_state.toml")
    assert candidate == replace(base, train=replace(base.train, reuse_gdn_state=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="GDN state reuse"):
        replace(candidate, train=replace(candidate.train, triton_gdn_output=False)).validate()


def test_state_with_compact_indices():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_state.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_state_indices.toml")
    assert candidate == replace(base, train=replace(base.train, hybridep_indices=True))


def test_dispatch_size_requires_moe_replay():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_state_indices.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_size.toml")
    assert candidate == replace(base, train=replace(base.train, reuse_dispatch_size=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Dispatch size"):
        replace(candidate, train=replace(candidate.train, replay_moe_tail=False)).validate()


def test_hc_grad_requires_joint_projection():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_size.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_hcgrad.toml")
    assert candidate == replace(base, train=replace(base.train, fused_hc_grad=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Fused HC gradient"):
        replace(candidate, train=replace(candidate.train, joint_hc_projection=False)).validate()


def test_replay_handle_replaces_size_cache():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_hcgrad.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_handle.toml")
    assert candidate == replace(base, train=replace(base.train, reuse_dispatch_size=False, reuse_dispatch_handle=True))
    assert base.fingerprint != candidate.fingerprint
    for invalid in (dict(reuse_dispatch_size=True), dict(hybridep_indices=False), dict(replay_moe_tail=False)):
        with pytest.raises(ValueError, match="Handle replay"):
            replace(candidate, train=replace(candidate.train, **invalid)).validate()


def test_strided_gate_requires_triton_output():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_handle.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_stride.toml")
    assert candidate == replace(base, train=replace(base.train, strided_gdn_gate=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Strided gate"):
        replace(candidate, train=replace(candidate.train, fused_gdn_input=True)).validate()


def test_qwen35_strided_gate_requires_flashqla_and_native_fused_norm():
    prefix = "qwen35_bf16_16128_g32_flashqla_core22_lrope_visionstack_headag_attn8_vgroup3"
    base = load_run_settings(RUN_CONFIGS / f"{prefix}_validate24.toml")
    candidate = load_run_settings(RUN_CONFIGS / f"{prefix}_strided_gate_validate24.toml")
    assert candidate == replace(base, train=replace(base.train, strided_gdn_gate=True))
    assert candidate.fingerprint != base.fingerprint
    for updates in ({"gdn_flashqla": False}, {"gdn_norm_fusion": False},
                    {"triton_gdn_output": True}, {"fused_gdn_layout": True}):
        with pytest.raises(ValueError, match="Qwen3.5 strided gate"):
            replace(candidate, train=replace(candidate.train, **updates)).validate()


def test_fused_gdn_layout_requires_strided_gate():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_stride.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_layout.toml")
    assert candidate == replace(base, train=replace(base.train, fused_gdn_layout=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Fused GDN layout"):
        replace(candidate, train=replace(candidate.train, strided_gdn_gate=False)).validate()


def test_dense_gradient_accumulation_recipe():
    base = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_bf16_supervised_output.toml")
    resident = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_bf16_resident48.toml")
    assert replace(base, train=replace(base.train, torch_fsdp2_accumulate_dense_layers=48)) == resident
    assert base.fingerprint != resident.fingerprint
    for count in (True, -1, 65):
        with pytest.raises(ValueError, match="Dense gradient accumulation"):
            replace(base, train=replace(base.train, torch_fsdp2_accumulate_dense_layers=count)).validate()


def test_vision_gradient_accumulation_recipe():
    base = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse.toml")
    resident = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_bf16_resident_vision.toml")
    assert replace(base, train=replace(base.train, torch_fsdp2_accumulate_vision_layers=True)) == resident
    assert base.fingerprint != resident.fingerprint
    with pytest.raises(ValueError, match="Vision gradient accumulation"):
        replace(resident, train=replace(resident.train, torch_fsdp2_vision_units=False)).validate()


@pytest.mark.parametrize("pack, gbs", [(16384, 32), (8192, 64)])
def test_selective_gdn_recompute_presets(pack, gbs):
    s = load_run_settings(RUN_CONFIGS / f"qwen35_bf16_{pack // 1024}k_gdn_recompute.toml")
    assert s.sft.pack_token_budget == pack and s.train.global_batch_size == gbs
    assert pack * gbs == 524288 and s.gradient_accumulation(8) == gbs // 8
    assert s.parallel.torch_fsdp2 and s.train.fp8 is None and s.train.supervised_output
    assert s.train.decoder_recompute_gdn_only and s.train.activation_recompute
    assert s.fingerprint != replace(s, train=replace(s.train, decoder_recompute_gdn_only=False)).fingerprint
    for conflict in ({"decoder_recompute_layers": 0}, {"decoder_recompute_group_size": 4},
                     {"cache_mlp_fc2_replay": True}, {"activation_recompute": False}):
        with pytest.raises(ValueError, match="decoder_recompute_gdn_only"):
            replace(s, train=replace(s.train, **conflict)).validate()


def test_scalar_prewarm_8k_presets():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_8k_compact_no_recompute.toml")
    warm = load_run_settings(RUN_CONFIGS / "qwen35_bf16_8k_compact_no_recompute_prewarm.toml")
    vision = load_run_settings(RUN_CONFIGS / "qwen35_bf16_8k_compact_vision_recompute_prewarm.toml")
    assert warm == replace(base, train=replace(base.train, prewarm_fsdp2_scalar_collectives=True))
    assert vision == replace(warm, train=replace(warm.train, activation_recompute=True, decoder_recompute_layers=0))
    assert len({base.fingerprint, warm.fingerprint, vision.fingerprint}) == 3

@pytest.mark.parametrize("retained", [4, 6])
def test_gva_retained_ffn_preset(retained):
    base = load_run_settings(RUN_CONFIGS / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse_gva.toml")
    trial = load_run_settings(RUN_CONFIGS / f"qwen35_bf16_gva_retain_ffn{retained}.toml")
    assert trial == replace(base, train=replace(base.train, decoder_retain_mlp_layers=retained))
    assert trial.fingerprint != base.fingerprint
    for conflict in ({"decoder_recompute_layers": 62}, {"decoder_recompute_gdn_only": True},
                     {"decoder_recompute_group_size": 1}, {"cache_mlp_fc2_replay": True}):
        with pytest.raises(ValueError, match="decoder_retain_mlp_layers"):
            replace(trial, train=replace(trial.train, **conflict)).validate()


def test_profiled_retained_ffns_preset():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_gva_static_vision_units.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_units_profiled_ffn3.toml")
    assert trial == replace(base, train=replace(base.train, decoder_retain_mlp_positions=(19, 21, 25)))
    assert trial.fingerprint != base.fingerprint
    for positions in ((0,), (2,), (65,), (True,), (21, 19), (19, 19)):
        with pytest.raises(ValueError, match="decoder_retain_mlp_positions"):
            replace(base, train=replace(base.train, decoder_retain_mlp_positions=positions)).validate()
    for conflict in ({"decoder_retain_mlp_layers": 4}, {"cache_mlp_fc2_replay": True},
                     {"decoder_recompute_group_size": 2}, {"activation_recompute": False}):
        with pytest.raises(ValueError, match="decoder_retain_mlp_positions"):
            replace(trial, train=replace(trial.train, **conflict)).validate()


@pytest.mark.parametrize("ffns", [4, 6])
def test_deferring_output_prefetch_only_changes_one_fsdp_schedule(ffns):
    base = load_run_settings(RUN_CONFIGS / f"qwen35_bf16_units_retain_ffn{ffns}.toml")
    trial = load_run_settings(RUN_CONFIGS / f"qwen35_bf16_units_ffn{ffns}_defer_head.toml")
    assert trial == replace(base, train=replace(base.train, defer_output_backward_prefetch=True))
    assert trial.fingerprint != base.fingerprint
    with pytest.raises(ValueError, match="defer_output_backward_prefetch"):
        replace(trial, train=replace(trial.train, defer_output_backward_prefetch="true")).validate()


def test_16k_retained_swiglu_recipes():
    keep24 = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep24.toml")
    gate24 = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep24_swiglu.toml")
    gate32 = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep32_swiglu.toml")
    assert gate24 == replace(keep24, train=replace(keep24.train, recompute_retained_swiglu=True))
    assert gate32 == replace(gate24, train=replace(gate24.train, decoder_retain_mlp_layers=32))
    assert len({keep24.fingerprint, gate24.fingerprint, gate32.fingerprint}) == 3
    with pytest.raises(ValueError, match="recompute_retained_swiglu"):
        replace(gate24, train=replace(gate24.train, decoder_retain_mlp_layers=0)).validate()


def test_keep24_long_static_recompile_limit_recipe():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep24_validate24.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep24_validate24_dynamo32.toml")
    assert trial == replace(base, train=replace(base.train, dynamo_recompile_limit=32))
    assert trial.train.train_iters == 24 and trial.fingerprint != base.fingerprint
    assert "dynamo_recompile_limit" not in base.snapshot_dict()["train"]
    assert trial.snapshot_dict()["train"]["dynamo_recompile_limit"] == 32
    for limit in (False, 0, -1, "32", 2.5):
        with pytest.raises(ValueError, match="dynamo_recompile_limit"):
            replace(base, train=replace(base.train, dynamo_recompile_limit=limit)).validate()


@pytest.mark.parametrize("suffix,positions", [("gdn2", (58, 60)), ("attn8", tuple(range(6, 64, 8)))])
def test_16k_retained_mixer_presets(suffix, positions):
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep32_swiglu.toml")
    trial = load_run_settings(RUN_CONFIGS / f"qwen35_bf16_16k_g32_keep32_swiglu_{suffix}.toml")
    assert trial == replace(base, train=replace(base.train, decoder_retain_mixer_positions=positions))
    assert "decoder_retain_mixer_positions" not in base.snapshot_dict()["train"]
    assert trial.snapshot_dict()["train"]["decoder_retain_mixer_positions"] == positions
    assert base.fingerprint != trial.fingerprint
    for invalid in ((True,), (-2,), (7,), (64,), (58, 58), (60, 58)):
        with pytest.raises(ValueError, match="decoder_retain_mixer_positions"):
            replace(trial, train=replace(trial.train, decoder_retain_mixer_positions=invalid)).validate()
    with pytest.raises(ValueError, match="decoder_retain_mixer_positions"):
        replace(trial, train=replace(trial.train, decoder_recompute_group_size=2)).validate()


def test_16k_gva_state_reuse_is_one_recipe_change():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep32_swiglu.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_keep32_swiglu_gdn_state.toml")
    assert trial == replace(base, train=replace(base.train, reuse_gdn_state=True))
    assert base.fingerprint != trial.fingerprint
    for change in ({"fla_grouped_value_heads": False}, {"activation_recompute": False}):
        with pytest.raises(ValueError, match="GDN state reuse"):
            replace(trial, train=replace(trial.train, **change)).validate()


def test_vision_fa3_only_changes_the_native_vision_attention_backend():
    cfg = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_core18_vision_fa3.toml")
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core18_te_gdn.toml")
    assert cfg == replace(base, train=replace(base.train, vision_fa3=True))
    assert cfg.data.host_vision_frame_offsets and cfg.gradient_accumulation(8) == 4
    for invalid in (
        replace(cfg, train=replace(cfg.train, vision_flash_attention=True)),
        replace(cfg, data=replace(cfg.data, host_vision_frame_offsets=False)),
    ):
        with pytest.raises(ValueError, match="vision_fa3"):
            invalid.validate()


def test_vision_flash_attention_is_opt_in_for_native_qwen35_tower():
    cfg = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_fa2.toml")
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_static_units_16k_g32_keep32_swiglu.toml")
    assert cfg == replace(base, train=replace(base.train, vision_flash_attention=True))
    assert cfg.fingerprint != base.fingerprint
    with pytest.raises(ValueError, match="vision_flash_attention"):
        replace(cfg, train=replace(cfg.train, vision_flash_attention=1)).validate()


@pytest.mark.parametrize("budget,ga,mixers", [(8192, 8, 32), (10752, 6, 20), (13568, 5, 10)])
def test_qwen35_spends_freed_activation_space_on_mixers(budget, ga, mixers):
    stem = f"qwen35_bf16_{budget}_g{8 * ga}_swiglu_grid"
    ctrl = load_run_settings(RUN_CONFIGS / (stem + ".toml"))
    test = load_run_settings(RUN_CONFIGS / (stem + "_mixers.toml"))
    assert test == replace(ctrl, train=replace(ctrl.train, decoder_retain_mixer_positions=tuple(range(64-2*mixers, 64, 2))))
    assert test.train.decoder_retain_mlp_layers == 32 and test.train.recompute_retained_swiglu
    assert test.sft.sequence_length == budget and test.sft.fixed_length_padding
    assert test.train.fp8 is None and test.train.precision == "bf16" and not test.train.optimizer_cpu_offload
    assert test.gradient_accumulation(8) == ga


def test_qwen35_resident_visual_stack_changes_one_sharding_option():
    folder = "qwen35_bf16_16k_g32_swiglu_balance_grid_resident"
    control = load_run_settings(RUN_CONFIGS / (folder + ".toml"))
    grouped = load_run_settings(RUN_CONFIGS / (folder + "_stack.toml"))
    assert grouped == replace(control, train=replace(control.train, torch_fsdp2_vision_stack=True))
    assert grouped.train.compile_static and grouped.train.compile_vision_units
    assert grouped.train.torch_fsdp2_accumulate_vision_layers and grouped.gradient_accumulation(8) == 4
    replace(grouped, train=replace(grouped.train, torch_fsdp2_accumulate_vision_layers=False)).validate()
    with pytest.raises(ValueError, match="vision stack"):
        replace(grouped, train=replace(grouped.train, torch_fsdp2_accumulate_vision_layers=False,
                                       torch_fsdp2_vision_units=False)).validate()


def test_qwen35_balanced_prefetch_only_moves_decoder_gather():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_balance_grid_frames.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_balance_grid_prefetch.toml")
    assert candidate == replace(base, train=replace(base.train, torch_fsdp2_forward_prefetch=True))
    assert candidate.train.torch_fsdp2_accumulate_vision_layers and candidate.train.compile_static


def test_vision_frame_offsets_are_optional_and_require_host_metadata():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_balance_grid_resident.toml")
    frames = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_balance_grid_frames.toml")
    assert frames == replace(base, data=replace(base.data, host_vision_frame_offsets=True))
    assert frames.fingerprint == base.fingerprint
    with pytest.raises(ValueError, match="host_vision_frame_offsets"):
        replace(frames, data=replace(frames.data, host_vision_grid=False)).validate()
    stack = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_balance_grid_stack_validate24.toml")
    assert stack == replace(base, train=replace(base.train, train_iters=24, save_interval=24, torch_fsdp2_vision_stack=True))


def test_selective_gdn_input_replay_recipe():
    name = "gdn_input_replay_positions"
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_swiglu_balance_grid_resident.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16k_g32_balance_grid_resident_gdn_input12.toml")
    positions = (2, 4, 8, 10, 12, 16, 20, 24, 26, 28, 32, 56)
    assert trial == replace(base, train=replace(base.train, gdn_input_replay_positions=positions))
    assert name not in base.snapshot_dict()["train"]
    assert trial.snapshot_dict()["train"][name] == positions
    assert base.fingerprint != trial.fingerprint
    for changes in ({name: (6,)}, {name: (1,)}, {name: (4, 4)}, {name: (4, 2)}, {name: (False,)},
                    {"decoder_retain_mixer_positions": (4,)}, {"activation_recompute": False}):
        with pytest.raises(ValueError, match=name):
            replace(trial, train=replace(trial.train, **changes)).validate()


def test_qwen35_low_memory_adam_preserves_training_precision_and_recipe():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_grid_resident.toml")
    moments = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_grid_adam_moments.toml")
    remainders = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_grid_adam_remainders.toml")
    assert moments == replace(base, train=replace(base.train, torch_fsdp2_bf16_adam_moments=True))
    assert remainders == replace(moments, train=replace(moments.train, torch_fsdp2_adam_master_remainders=True))
    assert moments.train.precision == "bf16" and moments.train.fp8 is None
    assert remainders.train.precision == "bf16" and remainders.train.fp8 is None


def test_qwen35_alternate_input_cache_depth_preserves_pack_identity():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_validate24.toml")
    three = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_slots3_validate24.toml")
    assert three == replace(base, data=replace(base.data, fixed_device_input_slots=3))
    assert three.fingerprint == base.fingerprint
    with pytest.raises(ValueError, match="fixed_device_input_slots"):
        replace(three, data=replace(three.data, fixed_device_inputs=False)).validate()


def test_segment_alignment_only_changes_opted_in_fixed_budget_snapshot():
    baseline = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core18.toml")
    aligned = replace(baseline, data=replace(baseline.data, pack_segment_alignment=4))
    aligned.validate()
    assert "pack_segment_alignment" not in baseline.snapshot_dict()["data"]
    assert aligned.snapshot_dict()["data"]["pack_segment_alignment"] == 4
    assert aligned.fingerprint != baseline.fingerprint
    for opt in [2, True, 0]:
        with pytest.raises(ValueError, match="pack_segment_alignment"):
            replace(baseline, data=replace(baseline.data, pack_segment_alignment=opt)).validate()
    with pytest.raises(ValueError, match="pack_segment_alignment"):
        replace(aligned, sft=replace(aligned.sft, pack_token_budget=16127)).validate()


def test_qwen35_native_cp_pilot_varies_only_context_parallel_size():
    cp1, cp2 = [load_run_settings(RUN_CONFIGS / f"qwen35_bf16_16128_g32_aligned_cp{cp}.toml")
                for cp in (1, 2)]
    assert cp2 == replace(cp1, parallel=replace(cp1.parallel, cp=2))
    for cfg, dp, ga in ((cp1, 8, 4), (cp2, 4, 8)):
        assert cfg.ordinary_dp_size(8) == dp and cfg.gradient_accumulation(dp) == ga
        assert cfg.sft.sequence_length == 16128 and cfg.sft.fixed_length_padding
        assert cfg.train.precision == "bf16" and cfg.train.fp8 is None and not cfg.train.optimizer_cpu_offload
        assert cfg.data.pack_segment_alignment == 4 and cfg.train.global_batch_size == 32
        assert cfg.parallel.torch_fsdp2 and not cfg.model.text_only and cfg.model.trainable == "all"
        assert not cfg.train.fused_gdn_input and cfg.train.gdn_kernel_backend == "transformer_engine"
        assert not any((cfg.data.balance_fixed_packs, cfg.train.vision_balance, cfg.data.host_vision_grid,
                        cfg.train.fla_grouped_value_heads, cfg.train.masked_head_chunk_rows,
                        cfg.train.gdn_core_recompute_positions, cfg.train.supervised_output))
    with pytest.raises(ValueError, match="CP2 requires"):
        replace(cp2, data=replace(cp2.data, pack_segment_alignment=1)).validate()
    with pytest.raises(ValueError, match="CP2 requires"):
        replace(cp2, train=replace(cp2.train, gdn_kernel_backend="fla")).validate()


def test_fixed_reference_pack_input_is_opt_in_and_identical_in_cp_pilots():
    ordinary = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_aligned_cp1.toml")
    ref1, ref2 = [load_run_settings(RUN_CONFIGS / f"qwen35_bf16_16128_g32_reference8_cp{cp}.toml")
                  for cp in (1, 2)]
    assert "fixed_pack_reference_dp" not in ordinary.snapshot_dict()["data"]
    assert ref1 == replace(ordinary, data=replace(ordinary.data, fixed_pack_reference_dp=8))
    assert ref2 == replace(ref1, parallel=replace(ref1.parallel, cp=2))
    assert ref1.fingerprint != ordinary.fingerprint
    with pytest.raises(ValueError, match="fixed_pack_reference_dp"):
        replace(ref1, data=replace(ref1.data, balance_fixed_packs=True)).validate()
    with pytest.raises(ValueError, match="fixed_pack_reference_dp"):
        replace(ref1, data=replace(ref1.data, mode="weighted", fixed_sources=())).validate()


def test_cp2_full_row_chunked_head_changes_only_head_storage_strategy():
    baseline = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_aligned_cp2_no_recompute.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_aligned_cp2_no_recompute_ce1024.toml")
    assert candidate == replace(baseline, train=replace(baseline.train, head_ce_chunk_rows=1024))
    assert candidate.data.pack_segment_alignment == 4 and candidate.parallel.cp == 2
    for unsupported in ({"cut_cross_entropy": True}, {"supervised_output": True}, {"masked_head_chunk_rows": 1024}):
        with pytest.raises(ValueError):
            replace(candidate, train=replace(candidate.train, **unsupported)).validate()


def test_cp2_vision_frames_preserve_pack_and_head_recipe():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_aligned_cp2_no_recompute_ce1024.toml")
    trial = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_aligned_cp2_no_recompute_ce1024_vision_frames.toml")
    assert trial == replace(base, train=replace(base.train, vision_dp_when_cp=True))
    assert trial.gradient_accumulation(4) == 8 and trial.sft.sequence_length == 16128
    assert "vision_dp_when_cp" not in base.snapshot_dict()["train"]
    assert trial.snapshot_dict()["train"]["vision_dp_when_cp"] and base.fingerprint != trial.fingerprint
    with pytest.raises(ValueError, match="vision_dp_when_cp"):
        replace(trial, parallel=replace(trial.parallel, cp=1)).validate()
    with pytest.raises(ValueError, match="vision_dp_when_cp"):
        replace(trial, train=replace(trial.train, vision_dp_when_cp=1)).validate()


def test_checkpoint_only_native_gated_attention_between_its_projections():
    base = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance_master_remainders.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance_master_remainders_attn4.toml")
    positions = (38, 46, 54, 62)
    assert candidate == replace(base, train=replace(base.train, attention_core_recompute_positions=positions))
    assert "attention_core_recompute_positions" not in base.snapshot_dict()["train"]
    assert candidate.fingerprint != base.fingerprint
    for updates in ({"attention_core_recompute_positions": (4,)}, {"attention_core_recompute_positions": (6, 6)},
                    {"attention_core_recompute_positions": (14, 6)}, {"decoder_retain_mixer_positions": (46,)},
                    {"decoder_retain_mlp_layers": 24}):
        with pytest.raises(ValueError, match="attention_core_recompute_positions|gdn_core_recompute_positions"):
            replace(candidate, train=replace(candidate.train, **updates)).validate()
    replace(candidate, train=replace(candidate.train, fused_language_absolute_rope=True)).validate()


def test_qwen38_dense_hsdp_64_uses_world_dp_and_persists_the_shard_size():
    preset = load_run_settings(RUN_CONFIGS / "qwen38_64gpu_hsdp_12k.toml")
    dp = preset.ordinary_dp_size(64)
    assert dp == preset.train.global_batch_size == 64
    assert preset.gradient_accumulation(dp) == 1
    assert preset.snapshot_dict()["train"]["torch_fsdp2_dense_shard_size"] == 16
    one_dimensional = replace(preset, train=replace(preset.train, torch_fsdp2_dense_shard_size=None))
    assert "torch_fsdp2_dense_shard_size" not in one_dimensional.snapshot_dict()["train"]
    assert preset.fingerprint != one_dimensional.fingerprint
    with pytest.raises(ValueError, match="shard size must divide ordinary DP size"):
        preset.ordinary_dp_size(56)
    with pytest.raises(ValueError, match="native FSDP2 wrapper schedule"):
        replace(preset, train=replace(preset.train, torch_fsdp2_accumulate_vision_layers=True)).validate()
