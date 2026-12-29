from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings


RUN_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "run"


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


def test_flash_static_compile_is_explicit_and_fingerprinted():
    base = load_run_settings(RUN_CONFIGS / "flash_next_16gpu_2k_frozen_engram_bucketed.toml")
    assert not base.train.flash_compile_static
    candidate = replace(base, train=replace(base.train, compile=True, flash_compile_static=True))
    candidate.validate()
    assert candidate.fingerprint != base.fingerprint
    for changes in (dict(flash_compile_static=True), dict(flash_compile_static="true")):
        with pytest.raises(ValueError, match="Static Flash-Next compile"):
            replace(base, train=replace(base.train, **changes)).validate()


def test_flash_eager_chunk_ce_boundary_is_explicit_and_fingerprinted():
    base = load_run_settings(RUN_CONFIGS / "flash_next_16gpu_2k_frozen_engram_bucketed.toml")
    assert not base.train.flash_compile_eager_chunked_ce
    with pytest.raises(ValueError, match="eager chunked CE boundary"):
        replace(base, train=replace(base.train, flash_compile_eager_chunked_ce=True)).validate()
    with pytest.raises(ValueError, match="eager chunked CE boundary"):
        replace(base, train=replace(base.train, flash_compile_eager_chunked_ce="true")).validate()
    candidate = replace(base, train=replace(base.train, compile=True, flash_compile_static=True,
                                          flash_compile_eager_chunked_ce=True))
    candidate.validate()
    static = replace(candidate, train=replace(candidate.train, flash_compile_eager_chunked_ce=False))
    assert candidate.fingerprint != static.fingerprint


def test_4k_static_compile_diagnostic_preserves_recipe_except_compile_settings():
    base = asdict(load_run_settings(RUN_CONFIGS / "flash_next_16gpu_native4k_ga1_shortcut_diagnostic.toml"))
    candidate = asdict(load_run_settings(
        RUN_CONFIGS / "flash_next_16gpu_native4k_ga1_shortcut_static_diagnostic.toml"))
    assert {key for key in base if base[key] != candidate[key]} == {"train"}
    changed = {key for key in base["train"] if base["train"][key] != candidate["train"][key]}
    assert changed == {"compile", "flash_compile_static", "flash_compile_eager_chunked_ce"}


def test_eager_ce_boundary_restores_exact_original_after_error():
    from qwen_sft.megatron.compile import flash_next_eager_chunked_ce_boundary
    from qwen_sft.megatron.flash_next import chunked_ce

    original = chunked_ce.chunked_native_ce
    with pytest.raises(RuntimeError, match="sentinel"):
        with flash_next_eager_chunked_ce_boundary():
            assert chunked_ce.chunked_native_ce is not original
            raise RuntimeError("sentinel")
    assert chunked_ce.chunked_native_ce is original


def test_flash_static_compile_hook_sets_static_scope(monkeypatch):
    from qwen_sft.megatron import compile as compile_module
    from qwen_sft.megatron.recipe import _make_compile_hook

    base = load_run_settings(RUN_CONFIGS / "flash_next_16gpu_2k_frozen_engram_bucketed.toml")
    candidate = replace(base, train=replace(base.train, compile=True, flash_compile_static=True))
    calls = []
    monkeypatch.setattr(compile_module, "compile_model", lambda models, **kwargs: calls.append(kwargs))
    _make_compile_hook(candidate)([])
    assert calls == [{"vision": False, "dynamic": False}]
    _make_compile_hook(replace(candidate, train=replace(candidate.train, flash_compile_static=False)))([])
    assert calls[-1] == {"vision": False}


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


def test_qwen4_ga16_local_compile_only_changes_compile_scope():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16.toml")
    local = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k_ga16_hc.toml")
    expected = replace(base, train=replace(base.train, compile=False, compile_hyper_connections=True))
    assert local.fingerprint == expected.fingerprint


def test_fsdp2_master_remainders_require_bf16_adam_moments():
    settings = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_torch_fsdp2_hsdp_12k.toml")
    enabled = replace(settings, train=replace(settings.train, torch_fsdp2_adam_master_remainders=True))
    enabled.validate()
    assert enabled.fingerprint != settings.fingerprint

    unsupported = replace(enabled, train=replace(enabled.train, torch_fsdp2_bf16_adam_moments=False))
    with pytest.raises(ValueError, match="master remainders require"):
        unsupported.validate()


def test_variable_packing_preserves_fixed_count_identity_and_supports_independent_tp_ep_sizes():
    full = load_run_settings(RUN_CONFIGS / "full_sft8.toml")
    legacy_params = asdict(full)
    del legacy_params["train"]["flash_compile_static"]
    del legacy_params["train"]["flash_compile_eager_chunked_ce"]
    del legacy_params["train"]["qsa_packed_shortcut"]
    del legacy_params["train"]["flash_streaming_dcp"]
    del legacy_params["data"]["flash_context_mode"]
    for key in ("mtp_loss_weight", "qsa_kl_weight", "qsa_query_chunk"):
        del legacy_params["train"][key]
    del legacy_params["train"]["stable_engram_reduction"]
    del legacy_params["train"]["cpu_optimizer_bucket_bytes"]
    del legacy_params["train"]["cpu_optimizer_pageable_master"]
    del legacy_params["data"]["text_path"], legacy_params["data"]["text_sha256"]
    del legacy_params["data"]["tp_batch_broadcast"]
    del legacy_params["data"]["precompute_mrope"]
    del legacy_params["data"]["fetch_cache"]
    del legacy_params["parallel"]["megatron_fsdp_version"]
    del legacy_params["parallel"]["torch_fsdp2"]
    del legacy_params["sft"]["pack_token_budget"]
    del legacy_params["train"]["te_fused_cross_entropy"]
    del legacy_params["train"]["overlap_cpu_optimizer_d2h_h2d"]
    del legacy_params["train"]["torch_fsdp2_forward_reshard_size"]
    del legacy_params["train"]["torch_fsdp2_hybrid_shard"]
    del legacy_params["train"]["torch_fsdp2_retain_dense_layers"]
    del legacy_params["train"]["torch_fsdp2_retain_expert_layers"]
    del legacy_params["train"]["torch_fsdp2_accumulate_expert_gradients"]
    del legacy_params["train"]["torch_fsdp2_bf16_adam_moments"]
    del legacy_params["train"]["torch_fsdp2_adam_master_remainders"]
    del legacy_params["train"]["torch_fsdp2_forward_prefetch"]
    del legacy_params["train"]["torch_fsdp2_keep_params"]
    del legacy_params["train"]["torch_fsdp2_vision_units"]
    del legacy_params["train"]["torch_fsdp2_engram_count_prefetch"]
    del legacy_params["train"]["optimizer_offload_fraction"]
    del legacy_params["train"]["optimizer_release_cache"]
    del legacy_params["train"]["compile_hyper_connections"]
    del legacy_params["train"]["triton_hc_write"]
    del legacy_params["train"]["joint_hc_projection"]
    del legacy_params["train"]["fused_hc_grad"]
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
    del legacy_params["train"]["fp8"]
    del legacy_params["train"]["fp8_recipe"]
    del legacy_params["train"]["fp8_param"]
    del legacy_params["train"]["compile_vision"]
    del legacy_params["train"]["gdn_kernel_backend"]
    del legacy_params["train"]["gdn_norm_fusion"]
    del legacy_params["train"]["fused_residual_rmsnorm"]
    del legacy_params["train"]["decoder_recompute_layers"]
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
        ({"precompute_mrope": True}, "packed Qwen4"),
        ({"torch_fsdp2_hybrid_shard": True}, "Hybrid sharding"),
        ({"moe_use_grouped_tensor": True}, "moe_use_grouped_tensor"),
    ):
        section = "data" if "precompute_mrope" in changes else "train"
        invalid = replace(settings, **{section: replace(getattr(settings, section), **changes)})
        with pytest.raises(ValueError, match=match):
            invalid.validate()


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
    with pytest.raises(ValueError, match="packed Qwen4 training"):
        replace(compact, sft=replace(compact.sft, packing=False, pack_token_budget=None)).validate()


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


def test_fused_gdn_layout_requires_strided_gate():
    base = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_stride.toml")
    candidate = load_run_settings(RUN_CONFIGS / "qwen4_16gpu_tulu_12k_layout.toml")
    assert candidate == replace(base, train=replace(base.train, fused_gdn_layout=True))
    assert base.fingerprint != candidate.fingerprint
    with pytest.raises(ValueError, match="Fused GDN layout"):
        replace(candidate, train=replace(candidate.train, strided_gdn_gate=False)).validate()
