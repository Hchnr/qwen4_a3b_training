"""Read project TOML independently of Megatron and the legacy training recipe."""

import hashlib
import json
import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from qwen_sft.assets import MODEL_SPECS, PINNED_MODEL_HASHES


@dataclass(frozen=True)
class DialogueDataSettings:
    action_root: str
    action_manifest_sha256: str
    vqa_root: str
    vqa_media_root: str
    vqa_manifest: str
    vqa_manifest_sha256: str
    # Offline indexing may begin before publication of the immutable pack plan.
    plan: str | None = None
    plan_sha256: str | None = None


@dataclass(frozen=True)
class DataSettings:
    manifest_toml: str
    expected_sources: int
    expected_ratio_sum: int
    manifest_sha256: str
    ordered_pairs_sha256: str
    episode_cache: str | None = None
    seed: int = 42
    mode: str = "weighted"
    fixed_sources: tuple[int, ...] = ()
    camera_policy: str = "causal_first"
    physical_workers: int = 0
    prefetch_limit: int = 0
    max_candidate_skips: int = 0
    tp_batch_broadcast: bool = False
    precompute_mrope: bool = False
    host_vision_grid: bool = False
    host_vision_frame_offsets: bool = False
    fixed_device_inputs: bool = False
    fixed_device_input_slots: int = 2
    fetch_cache: bool = True
    balance_fixed_packs: bool = False
    compact_pack_padding: bool = False
    pack_segment_alignment: int = 1
    fixed_pack_reference_dp: int | None = None
    text_path: str | None = None
    text_sha256: str | None = None
    flash_context_mode: str = "native"
    dialogue: DialogueDataSettings | None = None


@dataclass(frozen=True)
class SFTSettings:
    format: str = "act128-v1"
    numeric_scale: int = 1000
    chunk_rows: int = 2
    vision_token_budget: int = 256
    reserved_answer_tokens: int = 896
    max_sequence_length: int = 2048
    reasoning_effort: str = "off"
    packing: bool = False
    samples_per_pack: int = 2
    fixed_length_padding: bool = False
    pack_token_budget: int | None = None

    @property
    def samples_per_microbatch(self) -> int | None:
        if self.pack_token_budget is not None:
            return None
        return self.samples_per_pack if self.packing else 1

    @property
    def sequence_length(self) -> int:
        if self.pack_token_budget is not None:
            return self.pack_token_budget
        return self.max_sequence_length * (self.samples_per_pack if self.packing else 1)


@dataclass(frozen=True)
class ModelSettings:
    hf_path: str
    hf_revision: str
    text_only: bool = False
    trainable: str = "all"
    freeze_ngram_embeddings: bool = False
    ple_embedding_sharding: str = "ep"
    mtp: bool = False

    @property
    def spec(self):
        return MODEL_SPECS.get(self.hf_revision)

    @property
    def is_dense(self) -> bool:
        spec = self.spec
        return bool(spec and spec.dense)

    @property
    def is_qwen38(self) -> bool:
        spec = self.spec
        return bool(spec and spec.key == "qwen38")

    @property
    def is_qwen4(self) -> bool:
        spec = self.spec
        return bool(spec and spec.key == "qwen4")

    @property
    def is_qwen35(self) -> bool:
        spec = self.spec
        return bool(spec and spec.key == "qwen35")

    @property
    def dense_positions(self) -> int:
        """Hybrid decoder positions for dense Qwen3.5/Qwen3.8 (2 per HF layer)."""
        spec = self.spec
        return spec.megatron_layers if spec and spec.dense else 0

    @property
    def dense_ffn_positions(self) -> int:
        return self.dense_positions // 2

    @property
    def is_flash_next(self) -> bool:
        spec = self.spec
        return bool(spec and spec.key == "qwen38_flash_next")


@dataclass(frozen=True)
class ParallelSettings:
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 8
    etp: int = 1
    megatron_fsdp: bool = False
    megatron_fsdp_version: int = 2
    torch_fsdp2: bool = False


DIALOGUE_OPTIMIZER_FIELDS = (
    "vision_lr", "adam_beta1", "adam_beta2", "adam_eps", "weight_decay", "lr_decay_style",
    "weight_decay_all_params",
)


@dataclass(frozen=True)
class TrainingSettings:
    global_batch_size: int
    train_iters: int
    warmup_iters: int = 10
    save_interval: int = 20
    checkpoint_keep_last: int | None = None
    checkpoint_keep_every: int | None = None
    precision: str = "bf16"
    fp8: str | None = None
    fp8_recipe: str = "blockwise"
    fp8_param: bool = False
    micro_batch_size: int = 1
    lr: float = 1e-5
    min_lr: float = 1e-6
    vision_lr: float | None = None
    adam_beta1: float | None = None
    adam_beta2: float | None = None
    adam_eps: float | None = None
    weight_decay: float | None = None
    lr_decay_style: str | None = None
    weight_decay_all_params: bool = False
    clip_grad: float = 1.0
    async_save: bool = False
    strict_dataloader_state_load: bool = True
    router_metrics_interval: int = 0
    activation_recompute: bool = False
    flash_next_eager_layer: int | None = None
    compile: bool = False
    compile_vision: bool = False
    compile_static: bool = False
    dynamo_recompile_limit: int | None = None
    compile_vlm: bool = False
    compile_vision_units: bool = False
    vision_layer_cudagraphs: bool = False
    compile_hyper_connections: bool = False
    triton_hc_write: bool = False
    joint_hc_projection: bool = False
    fused_hc_grad: bool = False
    optimizer_cpu_offload: bool = False
    optimizer_offload_fraction: float = 1.0
    cpu_optimizer_bucket_bytes: int | None = None
    cpu_optimizer_pageable_master: bool = False
    cpu_optimizer_overlap_transfers: bool = False
    flash_streaming_dcp: bool = False
    optimizer_release_cache: bool = True
    ddp_bf16_grad_buffer: bool = False
    ddp_overlap_communication: bool = False
    te_fused_cross_entropy: bool = False
    vision_balance: bool = False
    vision_dp_when_cp: bool = False
    vision_balance_spill_all_gather: bool = False
    vision_flash_attention: bool = False
    vision_fa3: bool = False
    flash_attention_version: int | None = None
    cache_mlp_fc2_replay: bool = False
    cut_cross_entropy: bool = False
    head_ce_chunk_rows: int = 0
    masked_head_chunk_rows: int = 0
    dp_vocabulary_head: bool = False
    defer_masked_loss_validation: bool = False
    skip_masked_head_backward_unshard: bool = False
    supervised_output: bool = False
    fused_wgrad: bool = False
    fused_expert_activation: bool = False
    moe_use_grouped_tensor: bool = False
    replay_moe_tail: bool = False
    reuse_dispatch_size: bool = False
    reuse_dispatch_handle: bool = False
    moe_router_fusion: bool = False
    hybridep_indices: bool = False
    triton_gdn_output: bool = False
    strided_gdn_gate: bool = False
    fused_gdn_layout: bool = False
    reuse_gdn_state: bool = False
    host_engram: bool = False
    moe_flex_dispatcher: str | None = None
    hybridep_separate_permute: bool = False
    overlap_shared_expert: bool = False
    overlap_expert_wgrad: bool = False
    packed_gdn_metadata: bool = False
    packed_gdn_cuda_conv: bool = False
    fused_gdn_input: bool = False
    fla_grouped_value_heads: bool = False
    fused_vision_absolute_rope: bool = False
    fused_language_absolute_rope: bool = False
    gdn_kernel_backend: str | None = None
    gdn_flashqla: bool = False
    gdn_norm_fusion: bool = False
    fused_residual_rmsnorm: bool = False
    decoder_retain_mlp_layers: int = 0
    recompute_retained_swiglu: bool = False
    recompute_retained_ffn_norm: bool = False
    decoder_retain_mlp_positions: tuple[int, ...] = ()
    decoder_retain_mixer_positions: tuple[int, ...] = ()
    gdn_input_replay_positions: tuple[int, ...] = ()
    gdn_core_recompute_positions: tuple[int, ...] = ()
    attention_core_recompute_positions: tuple[int, ...] = ()
    reuse_terminal_mixer_output: bool = False
    decoder_recompute_gdn_only: bool = False
    vision_recompute_layers: int | None = None
    vision_recompute_group_size: int | None = None
    decoder_recompute_layers: int | None = None
    decoder_recompute_group_size: int | None = None
    overlap_cpu_optimizer_d2h_h2d: bool = False
    torch_fsdp2_forward_reshard_size: int | None = None
    torch_fsdp2_hybrid_shard: bool = False
    torch_fsdp2_dense_shard_size: int | None = None
    torch_fsdp2_retain_dense_layers: int = 0
    torch_fsdp2_accumulate_dense_layers: int = 0
    torch_fsdp2_accumulate_output_layer: bool = False
    torch_fsdp2_accumulate_vision_layers: bool = False
    torch_fsdp2_retain_expert_layers: int = 0
    torch_fsdp2_accumulate_expert_gradients: bool = False
    torch_fsdp2_bf16_adam_moments: bool = False
    torch_fsdp2_adam_master_remainders: bool = False
    prewarm_fsdp2_scalar_collectives: bool = False
    torch_fsdp2_copy_engine_all_gather: bool = False
    torch_fsdp2_decoder_slab_all_gather: bool = False
    torch_fsdp2_single_weight_all_gather: bool = False
    torch_fsdp2_forward_prefetch: bool = False
    torch_fsdp2_expert_prefetch: bool = False
    defer_output_backward_prefetch: bool = False
    torch_fsdp2_keep_params: bool = False
    torch_fsdp2_vision_units: bool = True
    torch_fsdp2_vision_stack: bool = False
    torch_fsdp2_engram_count_prefetch: bool = False
    mtp_loss_weight: float = 0.0
    qsa_kl_weight: float = 0.0
    qsa_query_chunk: int = 64
    stable_engram_reduction: bool = False
    lr_decay_iters: int | None = None
    loss_weighting: str = "token"
    static_packed_qsa: bool = False
    balance_dialogue_packs: bool = False

    def to_cfg_dict(self) -> dict:
        """Serialize the native Megatron config, omitting unset launch tuning."""
        from megatron.training.config.utils import serialize_dataclass

        omit = frozenset({"dynamo_recompile_limit"}) if self.dynamo_recompile_limit is None else frozenset()
        omit |= frozenset(key for key in DIALOGUE_OPTIMIZER_FIELDS if getattr(self, key) is None)
        if not self.torch_fsdp2_expert_prefetch:
            omit |= {"torch_fsdp2_expert_prefetch"}
        if not self.static_packed_qsa:
            omit |= {"static_packed_qsa"}
        if not self.balance_dialogue_packs:
            omit |= {"balance_dialogue_packs"}
        if self.loss_weighting == "token":
            omit |= {"loss_weighting"}
        for key in ("checkpoint_keep_last", "checkpoint_keep_every", "lr_decay_iters"):
            if getattr(self, key) is None:
                omit |= {key}
        if not self.weight_decay_all_params:
            omit |= {"weight_decay_all_params"}
        if self.vision_recompute_group_size is None:
            omit |= {"vision_recompute_group_size"}
        if not self.vision_balance_spill_all_gather:
            omit |= {"vision_balance_spill_all_gather"}
        if not self.vision_dp_when_cp:
            omit |= {"vision_dp_when_cp"}
        if not self.torch_fsdp2_copy_engine_all_gather:
            omit |= {"torch_fsdp2_copy_engine_all_gather"}
        if not self.torch_fsdp2_decoder_slab_all_gather:
            omit |= {"torch_fsdp2_decoder_slab_all_gather"}
        if not self.torch_fsdp2_single_weight_all_gather:
            omit |= {"torch_fsdp2_single_weight_all_gather"}
        if not self.vision_layer_cudagraphs:
            omit |= {"vision_layer_cudagraphs"}
        if not self.fused_language_absolute_rope:
            omit |= {"fused_language_absolute_rope"}
        if not self.vision_fa3:
            omit |= {"vision_fa3"}
        if not self.decoder_retain_mixer_positions:
            omit |= {"decoder_retain_mixer_positions"}
        if not self.attention_core_recompute_positions:
            omit |= {"attention_core_recompute_positions"}
        if not self.gdn_core_recompute_positions:
            omit |= {"gdn_core_recompute_positions"}
        if not self.packed_gdn_cuda_conv:
            omit |= {"packed_gdn_cuda_conv"}
        if not self.gdn_flashqla:
            omit |= {"gdn_flashqla"}
        if not self.gdn_input_replay_positions:
            omit |= {"gdn_input_replay_positions"}
        if not self.reuse_terminal_mixer_output:
            omit |= {"reuse_terminal_mixer_output"}
        return serialize_dataclass(self, skip_fields=omit)


@dataclass(frozen=True)
class RunSettings:
    data: DataSettings
    model: ModelSettings
    sft: SFTSettings
    parallel: ParallelSettings
    train: TrainingSettings

    def snapshot_dict(self) -> dict:
        settings = asdict(self)
        if not self.train.torch_fsdp2_expert_prefetch:
            del settings["train"]["torch_fsdp2_expert_prefetch"]
        if not self.train.static_packed_qsa:
            del settings["train"]["static_packed_qsa"]
        if not self.train.balance_dialogue_packs:
            del settings["train"]["balance_dialogue_packs"]
        if self.train.loss_weighting == "token":
            # Preserve the fingerprints of all existing token-normalized runs.
            del settings["train"]["loss_weighting"]
        for name in ("checkpoint_keep_last", "checkpoint_keep_every", "lr_decay_iters"):
            if getattr(self.train, name) is None:
                del settings["train"][name]
        if self.data.dialogue is None:
            del settings["data"]["dialogue"]
        for name in DIALOGUE_OPTIMIZER_FIELDS:
            if getattr(self.train, name) is None:
                del settings["train"][name]
        if not self.train.weight_decay_all_params:
            del settings["train"]["weight_decay_all_params"]
        if self.train.torch_fsdp2_dense_shard_size is None:
            del settings["train"]["torch_fsdp2_dense_shard_size"]
        if self.data.fixed_pack_reference_dp is None:
            del settings["data"]["fixed_pack_reference_dp"]
        if self.data.pack_segment_alignment == 1:
            del settings["data"]["pack_segment_alignment"]
        if not self.data.compact_pack_padding:
            del settings["data"]["compact_pack_padding"]
        if not self.train.vision_balance_spill_all_gather:
            del settings["train"]["vision_balance_spill_all_gather"]
        if not self.train.vision_dp_when_cp:
            del settings["train"]["vision_dp_when_cp"]
        if not self.train.torch_fsdp2_copy_engine_all_gather:
            del settings["train"]["torch_fsdp2_copy_engine_all_gather"]
        if not self.train.torch_fsdp2_decoder_slab_all_gather:
            del settings["train"]["torch_fsdp2_decoder_slab_all_gather"]
        if not self.train.torch_fsdp2_single_weight_all_gather:
            del settings["train"]["torch_fsdp2_single_weight_all_gather"]
        if self.train.dynamo_recompile_limit is None:
            del settings["train"]["dynamo_recompile_limit"]
        if not self.train.vision_layer_cudagraphs:
            del settings["train"]["vision_layer_cudagraphs"]
        if not self.train.decoder_retain_mixer_positions:
            del settings["train"]["decoder_retain_mixer_positions"]
        if not self.train.attention_core_recompute_positions:
            del settings["train"]["attention_core_recompute_positions"]
        if not self.train.gdn_core_recompute_positions:
            del settings["train"]["gdn_core_recompute_positions"]
        if not self.train.packed_gdn_cuda_conv:
            del settings["train"]["packed_gdn_cuda_conv"]
        if not self.train.gdn_flashqla:
            del settings["train"]["gdn_flashqla"]
        if not self.train.fused_language_absolute_rope:
            del settings["train"]["fused_language_absolute_rope"]
        if not self.train.gdn_input_replay_positions:
            del settings["train"]["gdn_input_replay_positions"]
        if not self.train.reuse_terminal_mixer_output:
            del settings["train"]["reuse_terminal_mixer_output"]
        if self.train.vision_recompute_group_size is None:
            del settings["train"]["vision_recompute_group_size"]
        # Retain old snapshots and fingerprints for configurations predating Flash Next.
        if self.train.flash_next_eager_layer is None:
            del settings["train"]["flash_next_eager_layer"]
        # Preserve previous run fingerprints unless this numerical change is enabled.
        if not self.train.stable_engram_reduction:
            del settings["train"]["stable_engram_reduction"]
        if self.train.cpu_optimizer_bucket_bytes is None:
            del settings["train"]["cpu_optimizer_bucket_bytes"]
        if not self.train.cpu_optimizer_pageable_master:
            del settings["train"]["cpu_optimizer_pageable_master"]
        if not self.train.cpu_optimizer_overlap_transfers:
            del settings["train"]["cpu_optimizer_overlap_transfers"]
        if not self.train.flash_streaming_dcp:
            del settings["train"]["flash_streaming_dcp"]
        if not self.model.is_flash_next:
            del settings["data"]["flash_context_mode"]
            for name in ("mtp_loss_weight", "qsa_kl_weight", "qsa_query_chunk"):
                del settings["train"][name]
        return settings

    @property
    def fingerprint(self) -> str:
        settings = self.snapshot_dict()
        # Transport does not change the samples, cursor, or loss seen by the model.
        if not self.model.text_only:
            del settings["data"]["text_path"], settings["data"]["text_sha256"]
        del settings["data"]["host_vision_frame_offsets"]
        del settings["data"]["fixed_device_inputs"], settings["data"]["fixed_device_input_slots"]
        del settings["data"]["tp_batch_broadcast"]
        del settings["data"]["precompute_mrope"], settings["data"]["host_vision_grid"]
        if not self.data.balance_fixed_packs:
            del settings["data"]["balance_fixed_packs"]
        if self.data.fetch_cache:
            del settings["data"]["fetch_cache"]
        if self.parallel.megatron_fsdp_version == 2:
            del settings["parallel"]["megatron_fsdp_version"]
        if not self.parallel.torch_fsdp2:
            del settings["parallel"]["torch_fsdp2"]
        if self.sft.pack_token_budget is None:
            # Preserve the fingerprint of existing fixed-count and unpacked runs.
            del settings["sft"]["pack_token_budget"]
        if not self.train.ddp_overlap_communication:
            del settings["train"]["ddp_overlap_communication"]
        if not self.train.ddp_bf16_grad_buffer:
            del settings["train"]["ddp_bf16_grad_buffer"]
        if not self.train.te_fused_cross_entropy:
            del settings["train"]["te_fused_cross_entropy"]
        if not self.train.fused_hc_grad:
            del settings["train"]["fused_hc_grad"]
        if not self.train.joint_hc_projection:
            del settings["train"]["joint_hc_projection"]
        if not self.train.triton_hc_write:
            del settings["train"]["triton_hc_write"]
        if not self.train.compile_hyper_connections:
            del settings["train"]["compile_hyper_connections"]
        if self.train.optimizer_release_cache:
            del settings["train"]["optimizer_release_cache"]
        if not self.train.vision_flash_attention:
            del settings["train"]["vision_flash_attention"]
        if not self.train.vision_fa3:
            del settings["train"]["vision_fa3"]
        if self.train.flash_attention_version is None:
            del settings["train"]["flash_attention_version"]
        if not self.train.vision_balance:
            del settings["train"]["vision_balance"]
        if not self.train.cache_mlp_fc2_replay:
            del settings["train"]["cache_mlp_fc2_replay"]
        if not self.train.skip_masked_head_backward_unshard:
            del settings["train"]["skip_masked_head_backward_unshard"]
        if not self.train.dp_vocabulary_head:
            del settings["train"]["dp_vocabulary_head"]
        if not self.train.defer_masked_loss_validation:
            del settings["train"]["defer_masked_loss_validation"]
        if not self.train.masked_head_chunk_rows:
            del settings["train"]["masked_head_chunk_rows"]
        if not self.train.head_ce_chunk_rows:
            del settings["train"]["head_ce_chunk_rows"]
        if not self.train.cut_cross_entropy:
            del settings["train"]["cut_cross_entropy"]
        if not self.train.supervised_output:
            del settings["train"]["supervised_output"]
        if not self.train.fused_wgrad:
            del settings["train"]["fused_wgrad"]
        if not self.train.reuse_gdn_state:
            del settings["train"]["reuse_gdn_state"]
        if not self.train.fused_gdn_layout:
            del settings["train"]["fused_gdn_layout"]
        if not self.train.strided_gdn_gate:
            del settings["train"]["strided_gdn_gate"]
        if not self.train.triton_gdn_output:
            del settings["train"]["triton_gdn_output"]
        if not self.train.hybridep_indices:
            del settings["train"]["hybridep_indices"]
        if not self.train.moe_router_fusion:
            del settings["train"]["moe_router_fusion"]
        if not self.train.reuse_dispatch_handle:
            del settings["train"]["reuse_dispatch_handle"]
        if not self.train.reuse_dispatch_size:
            del settings["train"]["reuse_dispatch_size"]
        if not self.train.replay_moe_tail:
            del settings["train"]["replay_moe_tail"]
        if not self.train.moe_use_grouped_tensor:
            del settings["train"]["moe_use_grouped_tensor"]
        if not self.train.fused_expert_activation:
            del settings["train"]["fused_expert_activation"]
        if not self.train.host_engram:
            del settings["train"]["host_engram"]
        if not self.train.hybridep_separate_permute:
            del settings["train"]["hybridep_separate_permute"]
        if self.train.moe_flex_dispatcher is None:
            del settings["train"]["moe_flex_dispatcher"]
        if not self.train.overlap_shared_expert:
            del settings["train"]["overlap_shared_expert"]
        if not self.train.overlap_expert_wgrad:
            del settings["train"]["overlap_expert_wgrad"]
        if not self.train.packed_gdn_metadata:
            del settings["train"]["packed_gdn_metadata"]
        if not self.train.fused_vision_absolute_rope:
            del settings["train"]["fused_vision_absolute_rope"]
        if not self.train.fla_grouped_value_heads:
            del settings["train"]["fla_grouped_value_heads"]
        if not self.train.fused_gdn_input:
            del settings["train"]["fused_gdn_input"]
        if self.train.gdn_kernel_backend is None:
            del settings["train"]["gdn_kernel_backend"]
        if not self.train.gdn_norm_fusion:
            del settings["train"]["gdn_norm_fusion"]
        if not self.train.fused_residual_rmsnorm:
            del settings["train"]["fused_residual_rmsnorm"]
        if not self.train.compile_vlm:
            del settings["train"]["compile_vlm"]
        if not self.train.compile_static:
            del settings["train"]["compile_static"]
        if not self.train.compile_vision_units:
            del settings["train"]["compile_vision_units"]
        if not self.train.compile_vision:
            del settings["train"]["compile_vision"]
        if self.train.fp8 is None:
            del settings["train"]["fp8"]
            del settings["train"]["fp8_recipe"]
        if not self.train.fp8_param:
            del settings["train"]["fp8_param"]
        if not self.train.decoder_retain_mlp_layers:
            del settings["train"]["decoder_retain_mlp_layers"]
        if not self.train.recompute_retained_ffn_norm:
            del settings["train"]["recompute_retained_ffn_norm"]
        if not self.train.recompute_retained_swiglu:
            del settings["train"]["recompute_retained_swiglu"]
        if not self.train.decoder_retain_mlp_positions:
            del settings["train"]["decoder_retain_mlp_positions"]
        if not self.train.decoder_recompute_gdn_only:
            del settings["train"]["decoder_recompute_gdn_only"]
        if self.train.vision_recompute_layers is None:
            del settings["train"]["vision_recompute_layers"]
        if self.train.decoder_recompute_layers is None:
            del settings["train"]["decoder_recompute_layers"]
        if self.train.decoder_recompute_group_size is None:
            del settings["train"]["decoder_recompute_group_size"]
        if not self.train.overlap_cpu_optimizer_d2h_h2d:
            del settings["train"]["overlap_cpu_optimizer_d2h_h2d"]
        if self.train.torch_fsdp2_forward_reshard_size is None:
            del settings["train"]["torch_fsdp2_forward_reshard_size"]
        if not self.train.torch_fsdp2_hybrid_shard:
            del settings["train"]["torch_fsdp2_hybrid_shard"]
        if self.train.torch_fsdp2_retain_dense_layers == 0:
            del settings["train"]["torch_fsdp2_retain_dense_layers"]
        if self.train.torch_fsdp2_accumulate_dense_layers == 0:
            del settings["train"]["torch_fsdp2_accumulate_dense_layers"]
        if not self.train.torch_fsdp2_accumulate_output_layer:
            del settings["train"]["torch_fsdp2_accumulate_output_layer"]
        if not self.train.torch_fsdp2_accumulate_vision_layers:
            del settings["train"]["torch_fsdp2_accumulate_vision_layers"]
        if self.train.torch_fsdp2_retain_expert_layers == 0:
            del settings["train"]["torch_fsdp2_retain_expert_layers"]
        if not self.train.torch_fsdp2_accumulate_expert_gradients:
            del settings["train"]["torch_fsdp2_accumulate_expert_gradients"]
        if not self.train.torch_fsdp2_bf16_adam_moments:
            del settings["train"]["torch_fsdp2_bf16_adam_moments"]
        if not self.train.torch_fsdp2_adam_master_remainders:
            del settings["train"]["torch_fsdp2_adam_master_remainders"]
        if not self.train.prewarm_fsdp2_scalar_collectives:
            del settings["train"]["prewarm_fsdp2_scalar_collectives"]
        if not self.train.torch_fsdp2_forward_prefetch:
            del settings["train"]["torch_fsdp2_forward_prefetch"]
        if not self.train.defer_output_backward_prefetch:
            del settings["train"]["defer_output_backward_prefetch"]
        if not self.train.torch_fsdp2_keep_params:
            del settings["train"]["torch_fsdp2_keep_params"]
        if not self.train.torch_fsdp2_vision_stack:
            del settings["train"]["torch_fsdp2_vision_stack"]
        if self.train.torch_fsdp2_vision_units:
            del settings["train"]["torch_fsdp2_vision_units"]
        if not self.train.torch_fsdp2_engram_count_prefetch:
            del settings["train"]["torch_fsdp2_engram_count_prefetch"]
        if self.train.optimizer_offload_fraction == 1.0:
            del settings["train"]["optimizer_offload_fraction"]
        encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    def gradient_accumulation(self, dp_size: int) -> int:
        if type(dp_size) is not int or dp_size < 1:
            raise ValueError("Ordinary data parallel size must be positive")
        accumulation, remainder = divmod(self.train.global_batch_size, dp_size * self.train.micro_batch_size)
        if remainder or accumulation < 1:
            raise ValueError("Global batch must be divisible by ordinary DP times micro batch size")
        if self.data.mode == "coverage" and self.train.train_iters * accumulation != self.data.expected_sources:
            raise ValueError("Coverage requires exactly one microbatch slot per source")
        return accumulation

    def ordinary_dp_size(self, world_size: int) -> int:
        parallel = self.parallel
        regular_grid = parallel.tp * parallel.pp * parallel.cp
        expert_grid = parallel.etp * parallel.ep * parallel.pp
        if type(world_size) is not int or world_size < 1 or world_size % regular_grid or world_size % expert_grid:
            raise ValueError("World size must be a positive multiple of both TP×PP×CP and ETP×EP×PP")
        if self.model.is_flash_next and world_size != 16:
            raise ValueError("Flash-Next production configuration requires 16 ranks")
        if self.model.is_qwen4 and self.data.dialogue is not None and world_size <= expert_grid:
            raise ValueError("Qwen4 dialogue requires at least two full EP8 nodes")
        if (not self.model.is_dense and parallel.megatron_fsdp
                and self.train.optimizer_cpu_offload and self.model.ple_embedding_sharding == "ep"
                and world_size != expert_grid):
            raise ValueError("Trainable Megatron FSDP Engram requires singleton expert data parallel groups")
        if self.train.host_engram and self.model.ple_embedding_sharding == "ep" and world_size != expert_grid:
            raise ValueError("Host Engram requires singleton expert data parallel groups")
        dp_size = world_size // regular_grid
        reshard_size = self.train.torch_fsdp2_forward_reshard_size
        if reshard_size is not None and dp_size % reshard_size:
            raise ValueError("Torch FSDP2 forward reshard size must divide ordinary DP size")
        dense_shard = self.train.torch_fsdp2_dense_shard_size
        if dense_shard is not None and dp_size % dense_shard:
            raise ValueError("Dense FSDP2 shard size must divide ordinary DP size")
        return dp_size

    def validate(self) -> None:
        data, sft, model, parallel, train = self.data, self.sft, self.model, self.parallel, self.train
        if type(train.static_packed_qsa) is not bool or train.static_packed_qsa and not (
            model.is_qwen4 and sft.packing and sft.fixed_length_padding and sft.sequence_length % 128 == 0
            and train.precision == "bf16" and train.fp8 is None and parallel.cp == 1
        ):
            raise ValueError("static_packed_qsa requires BF16 Qwen4 with fixed 128-aligned packs and CP1")
        if type(train.balance_dialogue_packs) is not bool or train.balance_dialogue_packs and not (
            model.is_qwen4 and data.dialogue is not None and train.loss_weighting == "sqrt"
            and data.dialogue.plan_sha256 == "2fdbde16c633a12e51b795da60cf045025fffd6a97208150340e8ae94ec629ad"
            and train.global_batch_size == 896 and sft.sequence_length == 33792 and train.train_iters == 3801
        ):
            raise ValueError("Pack balancing requires the pinned Qwen4 3-epoch dialogue schedule with sqrt loss")
        if train.loss_weighting not in ("token", "sqrt"):
            raise ValueError("loss_weighting must be token or sqrt")
        if train.loss_weighting == "sqrt" and not (
            model.is_qwen4 and data.dialogue is not None and parallel.torch_fsdp2
            and not data.fixed_device_inputs and not train.vision_balance
        ):
            raise ValueError("sqrt loss requires packed Qwen4 dialogue with CPU batch masks and native FSDP2")
        if type(train.flash_streaming_dcp) is not bool:
            raise ValueError('flash_streaming_dcp must be boolean')
        if train.flash_streaming_dcp and not (model.is_flash_next and parallel.megatron_fsdp
                and parallel.megatron_fsdp_version == 2 and train.precision == 'bf16' and not train.async_save):
            raise ValueError('flash_streaming_dcp requires Flash-Next BF16 Megatron FSDP v2 and synchronous saves')
        if type(train.cpu_optimizer_pageable_master) is not bool:
            raise ValueError('cpu_optimizer_pageable_master must be boolean')
        if type(train.cpu_optimizer_overlap_transfers) is not bool:
            raise ValueError('cpu_optimizer_overlap_transfers must be boolean')
        bucket = train.cpu_optimizer_bucket_bytes
        if bucket is not None and (type(bucket) is not int or bucket < 4 or bucket % 4):
            raise ValueError('cpu_optimizer_bucket_bytes must be a positive FP32-aligned integer')
        if train.cpu_optimizer_pageable_master and bucket is None:
            raise ValueError('pageable CPU master requires bounded optimizer staging')
        if train.cpu_optimizer_overlap_transfers and (bucket is None or train.cpu_optimizer_pageable_master):
            raise ValueError('CPU optimizer overlap requires bounded staging and pinned master')
        if bucket is not None and not (model.is_flash_next and model.freeze_ngram_embeddings
                                       and train.optimizer_cpu_offload and parallel.megatron_fsdp
                                       and parallel.megatron_fsdp_version == 2):
            raise ValueError('bounded CPU optimizer requires frozen Flash-Next with Megatron FSDP v2')
        if bucket is not None and (type(train.clip_grad) not in (int, float)
                                   or not math.isfinite(train.clip_grad) or train.clip_grad <= 0):
            raise ValueError('bounded CPU optimizer requires finite positive global clipping')
        if type(train.stable_engram_reduction) is not bool:
            raise ValueError("stable_engram_reduction must be a boolean")
        if train.stable_engram_reduction and not model.is_flash_next:
            raise ValueError("stable_engram_reduction requires the pinned Flash-Next model")
        if train.stable_engram_reduction and model.freeze_ngram_embeddings:
            raise ValueError("stable_engram_reduction requires a trainable n-gram table")
        if data.flash_context_mode not in {"native", "single_4096"}:
            raise ValueError("Unsupported Flash-Next context mode")
        if not model.is_flash_next and (data.flash_context_mode != "native" or train.mtp_loss_weight != 0
                                        or train.qsa_kl_weight != 0 or train.qsa_query_chunk != 64):
            raise ValueError("Flash-Next settings require its pinned model")
        if model.is_flash_next:
            weights = (train.mtp_loss_weight, train.qsa_kl_weight)
            if (not model.mtp or model.text_only or model.trainable != "all"
                    or model.ple_embedding_sharding != "world" or not train.host_engram
                    or not train.optimizer_cpu_offload or train.optimizer_offload_fraction != 1.0
                    or train.supervised_output or train.fp8 is not None or train.fp8_param
                    or (parallel.tp, parallel.pp, parallel.cp, parallel.etp, parallel.ep) != (1, 1, 1, 1, 8)
                    or not parallel.megatron_fsdp or parallel.megatron_fsdp_version != 2 or parallel.torch_fsdp2
                    or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in weights)
                    or type(train.qsa_query_chunk) is not int or train.qsa_query_chunk < 1):
                raise ValueError("Invalid strict Flash-Next training configuration")
            if data.flash_context_mode == "single_4096" and (sft.max_sequence_length != 4096 or sft.sequence_length != 4096):
                raise ValueError("single_4096 requires a 4096-token sample and pack")
        if dialogue := data.dialogue:
            if (not (model.is_qwen38 or model.is_qwen4)
                    or model.text_only or data.mode != "weighted" or data.fixed_sources
                    or (parallel.tp, parallel.pp, parallel.cp, parallel.etp) != (1, 1, 1, 1)
                    or not parallel.torch_fsdp2 or train.micro_batch_size != 1
                    or train.precision != "bf16" or train.fp8 is not None or train.fp8_param
                    or not sft.packing or not sft.fixed_length_padding or not sft.pack_token_budget
                    or sft.max_sequence_length > sft.pack_token_budget):
                raise ValueError("External dialogue requires Qwen3.8-27B or Qwen4-35B-A3B, "
                                 "BF16 TP1 Torch FSDP2 and fixed packing")
            if model.is_qwen38 and parallel.ep != 1:
                raise ValueError("Qwen3.8-27B dialogue requires EP1")
            if model.is_qwen4 and (
                parallel.ep != 8 or model.ple_embedding_sharding != "world"
                or model.trainable != "all" or train.optimizer_cpu_offload or train.host_engram
            ):
                raise ValueError("Qwen4 dialogue requires EP8, Torch FSDP2, WORLD Engram and full GPU SFT")
            if model.is_qwen4 and train.torch_fsdp2_forward_reshard_size is not None:
                raise ValueError("Qwen4 dialogue requires the default forward reshard policy")
            if model.is_qwen4 and (train.torch_fsdp2_bf16_adam_moments or train.torch_fsdp2_adam_master_remainders):
                raise ValueError("Qwen4 dialogue checkpoints require standard GPU AdamW states")
            paths = (dialogue.action_root, dialogue.vqa_root, dialogue.vqa_media_root, dialogue.vqa_manifest)
            if any(not isinstance(path, str) or not Path(path).is_absolute() for path in paths):
                raise ValueError("External dialogue roots and manifests must use absolute paths")
            if (dialogue.plan is None) != (dialogue.plan_sha256 is None) or (
                dialogue.plan is not None and (not isinstance(dialogue.plan, str) or not Path(dialogue.plan).is_absolute())
            ):
                raise ValueError("Set both the absolute dialogue plan directory and its SHA-256")
            hashes = [dialogue.action_manifest_sha256, dialogue.vqa_manifest_sha256]
            if dialogue.plan_sha256 is not None:
                hashes.append(dialogue.plan_sha256)
            if any(not isinstance(value, str) or len(value) != 64
                   or any(c not in "0123456789abcdef" for c in value) for value in hashes):
                raise ValueError("External dialogue manifests and plan require lowercase SHA-256 pins")
        if data.mode not in {"weighted", "fixed", "coverage"} or data.camera_policy != "causal_first":
            raise ValueError("Unsupported source mode or camera policy")
        if (data.mode == "fixed") != bool(data.fixed_sources):
            raise ValueError("fixed_sources is required exactly for fixed mode")
        if any(not 0 <= index < data.expected_sources for index in data.fixed_sources):
            raise ValueError("Fixed source position is outside the manifest")
        if min(data.max_candidate_skips, data.physical_workers, data.prefetch_limit) < 0:
            raise ValueError("Worker, prefetch and skip limits must be nonnegative")
        if bool(data.physical_workers) != bool(data.prefetch_limit):
            raise ValueError("Threaded prefetch requires both physical_workers and prefetch_limit")
        if type(data.tp_batch_broadcast) is not bool:
            raise ValueError("tp_batch_broadcast must be a boolean")
        if type(data.precompute_mrope) is not bool:
            raise ValueError("precompute_mrope must be a boolean")
        if type(train.vision_balance) is not bool or train.vision_balance and (
            not model.is_dense or not parallel.torch_fsdp2 or train.fp8 is not None or train.compile_vlm
            or (train.compile_vision and not train.compile_vision_units)
            or model.text_only or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1)
        ):
            raise ValueError("vision_balance requires dense Qwen3.5/Qwen3.8 BF16 FSDP2 with an eager vision entry and TP=PP=CP=1")
        if type(train.vision_balance_spill_all_gather) is not bool or (
            train.vision_balance_spill_all_gather and not train.vision_balance
        ):
            raise ValueError("vision_balance_spill_all_gather requires vision_balance")
        if type(train.vision_fa3) is not bool or train.vision_fa3 and (
            train.vision_flash_attention or train.precision != "bf16" or not data.host_vision_frame_offsets
        ):
            raise ValueError("vision_fa3 requires BF16 host frame offsets and a single vision attention backend")
        if type(train.vision_flash_attention) is not bool or (train.vision_flash_attention or train.vision_fa3) and (
            model.text_only or not parallel.torch_fsdp2 or train.fp8 is not None
            or train.compile_vlm or (train.compile_vision and not train.compile_vision_units)
            or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1)
        ):
            raise ValueError("vision_flash_attention requires BF16 VL FSDP2 with eager vision metadata and TP=PP=CP=1")
        flash_attention_version = train.flash_attention_version
        if flash_attention_version is not None and (
            type(flash_attention_version) is not int or flash_attention_version != 2
            or not model.is_dense or train.precision != "bf16" or train.fp8 is not None
            or not train.vision_flash_attention or not sft.packing or data.pack_segment_alignment != 1
        ):
            raise ValueError("FlashAttention 2 requires BF16 dense packed VL with vision FlashAttention and no inter-segment padding")
        if type(data.host_vision_frame_offsets) is not bool or (data.host_vision_frame_offsets and not (
            data.host_vision_grid and data.fetch_cache
        )):
            raise ValueError("host_vision_frame_offsets requires host_vision_grid and fetch_cache")
        if type(data.host_vision_grid) is not bool:
            raise ValueError("host_vision_grid must be a boolean")
        if data.host_vision_grid and (
            model.text_only or train.fp8 is not None
            or (train.compile_vision and not train.compile_vision_units) or train.compile_vlm
            or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1)
        ):
            raise ValueError("host_vision_grid requires BF16 VL training with TP=PP=CP=1 and eager vision geometry")
        if type(data.fixed_device_inputs) is not bool or (data.fixed_device_inputs and (
            model.text_only or train.precision != "bf16" or train.fp8 is not None
            or data.mode != "fixed" or not data.fetch_cache or data.tp_batch_broadcast
        )):
            raise ValueError("fixed_device_inputs requires fixed cached BF16 VL Action58 batches on each rank")
        if type(data.balance_fixed_packs) is not bool or data.balance_fixed_packs and not (
            model.is_dense and not model.text_only and parallel.torch_fsdp2 and train.precision == "bf16"
            and not train.fp8 and (parallel.tp, parallel.pp, parallel.cp, parallel.ep, parallel.etp) == (1, 1, 1, 1, 1)
            and data.mode == "fixed" and data.fetch_cache
            and sft.packing and sft.pack_token_budget is not None and sft.fixed_length_padding
            and train.global_batch_size == 32 and train.micro_batch_size == 1
        ):
            raise ValueError("balance_fixed_packs requires fixed cached dense Qwen3.5/Qwen3.8 DP8 packing with GBS32 and MBS1")
        if type(data.fixed_device_input_slots) is not int or not 2 <= data.fixed_device_input_slots <= 4 or (
            data.fixed_device_input_slots != 2 and not data.fixed_device_inputs
        ):
            raise ValueError("fixed_device_input_slots must be 2 to 4 and requires fixed_device_inputs to change")
        if type(data.fetch_cache) is not bool:
            raise ValueError("fetch_cache must be a boolean")
        if data.precompute_mrope and not sft.packing:
            raise ValueError("precompute_mrope requires packed training")
        if ((sft.format, sft.numeric_scale, sft.reasoning_effort) != ("act128-v1", 1000, "off")
                or min(sft.chunk_rows, sft.vision_token_budget, sft.reserved_answer_tokens) < 1
                or sft.reserved_answer_tokens >= sft.max_sequence_length):
            raise ValueError("Unsupported action text format or invalid input budget")
        if (type(sft.packing) is not bool or type(sft.fixed_length_padding) is not bool
                or type(sft.samples_per_pack) is not int or sft.samples_per_pack < 2):
            raise ValueError("SFT packing and fixed_length_padding must be booleans, with at least two samples per pack")
        if sft.pack_token_budget is not None and (
            type(sft.pack_token_budget) is not int or sft.pack_token_budget < 1
            or not (sft.packing and sft.fixed_length_padding)
        ):
            raise ValueError("pack_token_budget requires a positive integer and enables variable packing with fixed padding")
        if type(data.compact_pack_padding) is not bool or data.compact_pack_padding and not (
            not model.text_only and parallel.torch_fsdp2
            and (parallel.tp, parallel.pp, parallel.cp) == (1, 1, 1)
            and train.precision == "bf16" and train.fp8 is None and sft.packing and sft.fixed_length_padding
        ):
            raise ValueError("compact_pack_padding requires fixed-length packed BF16 VL FSDP2 with TP=PP=CP=1")
        alignment = data.pack_segment_alignment
        if type(alignment) is not int or alignment not in (1, 4) or alignment > 1 and not (
            not model.text_only and sft.pack_token_budget
            and sft.pack_token_budget % alignment == 0 and sft.max_sequence_length % alignment == 0
        ):
            raise ValueError("pack_segment_alignment=4 requires Action58 VL training with aligned pack and segment limits")
        if data.fixed_pack_reference_dp is not None and not (
            type(data.fixed_pack_reference_dp) is int and data.fixed_pack_reference_dp == 8
            and model.is_dense and not model.text_only and data.mode == "fixed" and data.fetch_cache
            and data.pack_segment_alignment == 4 and not data.balance_fixed_packs and not data.tp_batch_broadcast
            and parallel.tp == 1 and train.global_batch_size == 32 and train.micro_batch_size == 1
        ):
            raise ValueError("fixed_pack_reference_dp=8 requires aligned fixed cached Action58 packs, TP1 and GBS32")
        if data.mode == "coverage" and sft.packing:
            raise ValueError("Coverage requires an unpacked sample per source and optimizer update")
        if model.text_only:
            if (model.is_dense or model.trainable != "all" or not data.text_path or not data.text_sha256
                    or data.mode != "weighted" or not sft.pack_token_budget
                    or sft.max_sequence_length > sft.sequence_length or parallel.tp != 1):
                raise ValueError("Text SFT requires Qwen4 TP1, a hashed text shard and fixed token packing")
        elif data.text_path or data.text_sha256:
            raise ValueError("Text shards require text_only")
        if ((model.mtp and not model.is_flash_next) or model.trainable not in {"all", "last_block"}
                or type(model.freeze_ngram_embeddings) is not bool
                or (not model.is_flash_next and model.freeze_ngram_embeddings != (model.trainable == "last_block"))
                or model.ple_embedding_sharding not in ("ep", "world")
                or model.hf_revision not in PINNED_MODEL_HASHES):
            raise ValueError("Unsupported model variant or revision")
        if (
            type(parallel.tp) is not int or parallel.tp not in (1, 2, 4, 8)
            or (parallel.pp, parallel.etp) != (1, 1) or type(parallel.cp) is not int or parallel.cp not in (1, 2)
            or type(parallel.ep) is not int or parallel.ep < 1
        ):
            raise ValueError("The VL recipe requires TP in {1, 2, 4, 8}, PP=ETP=1, CP in {1, 2} and positive EP")
        if type(train.vision_dp_when_cp) is not bool or (train.vision_dp_when_cp and parallel.cp != 2):
            raise ValueError("vision_dp_when_cp requires the native dense Qwen3.5/Qwen3.8 CP2 Action58 recipe")
        if parallel.cp == 2 and not (
            model.is_dense and not model.text_only and parallel.tp == 1 and parallel.torch_fsdp2
            and train.precision == "bf16" and train.fp8 is None and not train.optimizer_cpu_offload
            and data.pack_segment_alignment == 4 and train.gdn_kernel_backend == "transformer_engine"
            and not (train.fused_gdn_input or train.supervised_output or train.cut_cross_entropy
                     or train.masked_head_chunk_rows)
        ):
            raise ValueError("CP2 requires aligned dense Qwen3.5/Qwen3.8 BF16 TP1 Torch FSDP2 Action58 packs, a GPU optimizer, "
                             "unfused native TE GDN and native or full-row chunked cross entropy")
        if model.is_dense and (parallel.ep != 1 or model.trainable != "all" or train.router_metrics_interval):
            raise ValueError("Dense Qwen3.5/Qwen3.8 training requires full SFT with EP=1 and no router metrics")
        if parallel.tp > 1 and (not sft.fixed_length_padding or sft.sequence_length % parallel.tp):
            raise ValueError("Tensor parallelism requires a fixed padded sequence length divisible by TP")
        if any(type(flag) is not bool for flag in (parallel.megatron_fsdp, parallel.torch_fsdp2)):
            raise ValueError("FSDP flags must be booleans")
        if type(parallel.megatron_fsdp_version) is not int or parallel.megatron_fsdp_version not in (1, 2):
            raise ValueError("megatron_fsdp_version must be 1 or 2")
        if parallel.megatron_fsdp_version == 1 and not parallel.megatron_fsdp:
            raise ValueError("Megatron FSDP v1 requires megatron_fsdp")
        if parallel.torch_fsdp2 and (parallel.megatron_fsdp or parallel.tp != 1):
            raise ValueError("Native Torch FSDP2 requires TP=1 and Megatron FSDP disabled")
        if parallel.torch_fsdp2 and not model.is_dense and (
            model.trainable != "all" or model.ple_embedding_sharding != "world"
            or parallel.ep < 2 or not sft.fixed_length_padding
            or not (train.compile or train.compile_hyper_connections)
        ):
            raise ValueError("Qwen4 Torch FSDP2 requires full SFT, WORLD Engram, EP and fixed-length compile")
        if any(type(flag) is not bool for flag in (train.activation_recompute, train.compile, train.optimizer_cpu_offload)):
            raise ValueError("Activation recomputation, compile and optimizer CPU offload require boolean flags")
        if type(train.fused_hc_grad) is not bool or (train.fused_hc_grad and not train.joint_hc_projection):
            raise ValueError("Fused HC gradient requires joint HC projection")
        if type(train.joint_hc_projection) is not bool or (
            train.joint_hc_projection and not train.compile_hyper_connections
        ):
            raise ValueError("Joint HC projection requires compiled hyper connections")
        if type(train.triton_hc_write) is not bool or (train.triton_hc_write and not train.compile_hyper_connections):
            raise ValueError("Triton HC write requires compiled hyper connections")
        if type(train.compile_hyper_connections) is not bool:
            raise ValueError("compile_hyper_connections must be a boolean")
        if train.compile_hyper_connections and (model.is_dense or not sft.fixed_length_padding):
            raise ValueError("compile_hyper_connections requires fixed-length Qwen4 training")
        if type(train.optimizer_release_cache) is not bool:
            raise ValueError("optimizer_release_cache must be a boolean")
        fraction = train.optimizer_offload_fraction
        if type(fraction) not in (float, int) or not 0 < fraction <= 1:
            raise ValueError("optimizer_offload_fraction must be greater than zero and at most one")
        if fraction != 1.0 and (not train.optimizer_cpu_offload or parallel.megatron_fsdp):
            raise ValueError("A partial optimizer_offload_fraction requires the native hybrid optimizer")
        if type(train.ddp_bf16_grad_buffer) is not bool or (train.ddp_bf16_grad_buffer and (
            not model.is_dense or parallel.tp != 1 or parallel.torch_fsdp2 or parallel.megatron_fsdp
            or train.fp8 is not None or train.optimizer_cpu_offload
        )):
            raise ValueError("ddp_bf16_grad_buffer requires dense Qwen3.5/Qwen3.8 BF16 native DDP, TP=1 and a GPU optimizer")
        if type(train.ddp_overlap_communication) is not bool or (
            train.ddp_overlap_communication and not train.ddp_bf16_grad_buffer
        ):
            raise ValueError("ddp_overlap_communication requires the native BF16 DDP gradient buffer")
        if type(train.te_fused_cross_entropy) is not bool:
            raise ValueError("te_fused_cross_entropy must be a boolean")
        if type(train.cache_mlp_fc2_replay) is not bool or (train.cache_mlp_fc2_replay and (
            not model.is_dense or not parallel.torch_fsdp2 or train.fp8 is not None
            or not train.activation_recompute or train.fused_wgrad
        )):
            raise ValueError("cache_mlp_fc2_replay requires dense Qwen3.5/Qwen3.8 BF16 FSDP2 with checkpointed activations")
        if type(train.skip_masked_head_backward_unshard) is not bool or (
            train.skip_masked_head_backward_unshard and not train.masked_head_chunk_rows
        ):
            raise ValueError("skip_masked_head_backward_unshard requires the Action58 masked head")
        if type(train.masked_head_chunk_rows) is not int or train.masked_head_chunk_rows < 0:
            raise ValueError("masked_head_chunk_rows must be a nonnegative integer")
        if type(train.defer_masked_loss_validation) is not bool or (
            train.defer_masked_loss_validation and not train.masked_head_chunk_rows
        ):
            raise ValueError("defer_masked_loss_validation requires the Action58 masked head")
        if type(train.dp_vocabulary_head) is not bool or train.dp_vocabulary_head and (
            not train.masked_head_chunk_rows or data.mode != "fixed" or not sft.fixed_length_padding
            or train.skip_masked_head_backward_unshard or train.torch_fsdp2_accumulate_output_layer
            or train.defer_output_backward_prefetch or train.torch_fsdp2_single_weight_all_gather
            or train.torch_fsdp2_keep_params or train.torch_fsdp2_forward_reshard_size is not None
        ):
            raise ValueError("dp_vocabulary_head requires fixed-length Action58 masked-head packs and ordinary head sharding")
        if train.masked_head_chunk_rows and (
            model.text_only or not parallel.torch_fsdp2 or not sft.packing
            or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1) or train.fp8 is not None or train.precision != "bf16"
            or train.head_ce_chunk_rows or train.supervised_output or train.cut_cross_entropy
        ):
            raise ValueError("masked_head_chunk_rows requires the packed Action58 BF16 TP1/PP1/CP1 Torch FSDP2 head")
        if type(train.head_ce_chunk_rows) is not int or train.head_ce_chunk_rows < 0:
            raise ValueError("head_ce_chunk_rows must be a nonnegative integer")
        if train.head_ce_chunk_rows and (
            not parallel.torch_fsdp2 or parallel.tp != 1
            or train.fp8 is not None or train.precision != "bf16" or train.supervised_output or train.cut_cross_entropy
        ):
            raise ValueError("head_ce_chunk_rows requires a full-row BF16 TP1 Torch FSDP2 head")
        if type(train.cut_cross_entropy) is not bool:
            raise ValueError("cut_cross_entropy must be a boolean")
        if train.cut_cross_entropy and (
            not parallel.torch_fsdp2 or train.fp8 is not None or train.precision != "bf16"
        ):
            raise ValueError("Cut cross entropy requires BF16 with Torch FSDP2")
        if train.cut_cross_entropy and train.supervised_output:
            raise ValueError("Choose one output projection path for the language head")
        if type(train.supervised_output) is not bool:
            raise ValueError("supervised_output must be a boolean")
        if train.supervised_output:
            if not sft.packing:
                raise ValueError("supervised_output requires packed training")
            if model.is_dense and (parallel.tp != 1 or train.fp8 is not None):
                raise ValueError("Dense supervised_output requires Qwen3.5/Qwen3.8 BF16 with TP=1")
        if type(train.fused_wgrad) is not bool:
            raise ValueError("fused_wgrad must be a boolean")
        if train.fused_wgrad and (model.is_dense or parallel.megatron_fsdp or parallel.torch_fsdp2):
            raise ValueError("fused_wgrad requires the Qwen4 native DDP gradient buffers")
        if type(train.fused_gdn_layout) is not bool or (train.fused_gdn_layout and not train.strided_gdn_gate):
            raise ValueError("Fused GDN layout requires strided gate preparation")
        if type(train.strided_gdn_gate) is not bool:
            raise ValueError("Strided gate requires a boolean")
        if train.strided_gdn_gate:
            if model.is_qwen35:
                if (not train.gdn_flashqla or not train.gdn_norm_fusion
                        or train.triton_gdn_output or train.fused_gdn_layout):
                    raise ValueError("Qwen3.5 strided gate requires FlashQLA and native fused GDN output norm")
            elif not train.triton_gdn_output or train.fused_gdn_input:
                raise ValueError("Strided gate requires Triton GDN output and native input preparation")
        if train.reuse_gdn_state and model.is_dense:
            if (not train.fla_grouped_value_heads or not parallel.torch_fsdp2 or not sft.packing
                    or not train.activation_recompute or train.decoder_recompute_layers == 0):
                raise ValueError("GDN state reuse requires packed dense Qwen3.5/Qwen3.8 BF16 FSDP2 with checkpointed FLA GVA")
        elif train.reuse_gdn_state and (
            not train.triton_gdn_output or not train.activation_recompute or train.compile or parallel.pp != 1
        ):
            raise ValueError("GDN state reuse requires checkpointed Triton GDN output with PP=1")
        if type(train.reuse_gdn_state) is not bool:
            raise ValueError("GDN state reuse must be a boolean")
        if type(train.triton_gdn_output) is not bool or (train.triton_gdn_output and (
            model.is_dense or not sft.packing or parallel.tp != 1 or parallel.cp != 1
        )):
            raise ValueError("Triton GDN output requires packed Qwen4 with TP=CP=1")
        if type(train.hybridep_indices) is not bool or (train.hybridep_indices and not train.moe_router_fusion):
            raise ValueError("HybridEP indices require the fused router")
        if type(train.moe_router_fusion) is not bool or (
            train.moe_router_fusion and (model.is_dense or train.moe_flex_dispatcher != "hybridep")
        ):
            raise ValueError("Fused router requires Qwen4 HybridEP")
        if type(train.reuse_dispatch_handle) is not bool or (train.reuse_dispatch_handle and (
            not train.replay_moe_tail or not train.hybridep_indices or train.reuse_dispatch_size
        )):
            raise ValueError("Handle replay requires compact MoE tail replay without separate size reuse")
        if type(train.reuse_dispatch_size) is not bool or (train.reuse_dispatch_size and not train.replay_moe_tail):
            raise ValueError("Dispatch size reuse requires MoE tail replay")
        if type(train.replay_moe_tail) is not bool or (train.replay_moe_tail and (
            not train.moe_use_grouped_tensor or train.moe_flex_dispatcher != "hybridep"
            or not train.activation_recompute or train.compile or not parallel.torch_fsdp2
            or parallel.pp != 1 or parallel.tp != 1 or parallel.cp != 1 or train.overlap_shared_expert
        )):
            raise ValueError("MoE tail replay requires checkpointed HybridEP GroupedTensor with TP=PP=CP=1")
        if type(train.moe_use_grouped_tensor) is not bool or train.moe_use_grouped_tensor and model.is_dense:
            raise ValueError("moe_use_grouped_tensor requires a boolean and the Qwen4 MoE recipe")
        if type(train.fused_expert_activation) is not bool or train.fused_expert_activation and model.is_dense:
            raise ValueError("fused_expert_activation requires a boolean and the Qwen4 MoE recipe")
        if type(train.host_engram) is not bool:
            raise ValueError("host_engram must be a boolean")
        if model.ple_embedding_sharding == "world":
            megatron_world = (
                parallel.megatron_fsdp and parallel.megatron_fsdp_version == 2 and train.optimizer_cpu_offload
            )
            if model.is_dense or model.trainable != "all" or not (megatron_world or parallel.torch_fsdp2):
                raise ValueError("WORLD Engram requires full Qwen4 Megatron FSDP v2 with CPU AdamW or Torch FSDP2")
        if train.host_engram and (
            model.is_dense or model.trainable != "all" or not train.optimizer_cpu_offload
            or (parallel.megatron_fsdp and parallel.megatron_fsdp_version != 2)
        ):
            raise ValueError("host_engram requires full Qwen4 native DDP or Megatron FSDP v2 with CPU AdamW")
        if type(train.hybridep_separate_permute) is not bool or (
            train.hybridep_separate_permute and train.moe_flex_dispatcher != "hybridep"
        ):
            raise ValueError("Separate permutation requires HybridEP")
        if train.moe_flex_dispatcher not in (None, "ncclep", "deepep", "hybridep"):
            raise ValueError("moe_flex_dispatcher must be ncclep, deepep or hybridep")
        if train.moe_flex_dispatcher and (model.is_dense or parallel.ep < 2):
            raise ValueError("moe_flex_dispatcher requires Qwen4 expert parallelism")
        if train.moe_flex_dispatcher == "hybridep" and not sft.fixed_length_padding:
            raise ValueError("HybridEP requires fixed-length Action58 batches")
        if type(train.overlap_shared_expert) is not bool:
            raise ValueError("overlap_shared_expert must be a boolean")
        if train.overlap_shared_expert and (model.is_dense or parallel.ep < 2 or parallel.megatron_fsdp):
            raise ValueError("Shared-expert overlap requires Qwen4 expert parallelism with DDP or Torch FSDP2")
        if type(train.overlap_expert_wgrad) is not bool:
            raise ValueError("overlap_expert_wgrad must be a boolean")
        if train.overlap_expert_wgrad and (
            model.is_dense or parallel.ep < 2 or parallel.megatron_fsdp or parallel.torch_fsdp2
        ):
            raise ValueError("overlap_expert_wgrad requires Qwen4 expert parallelism with native DDP")
        if type(train.packed_gdn_metadata) is not bool:
            raise ValueError("packed_gdn_metadata must be a boolean")
        if type(train.packed_gdn_cuda_conv) is not bool or train.packed_gdn_cuda_conv and not (
            model.is_dense and not model.text_only and parallel.torch_fsdp2 and sft.packing
            and (parallel.tp, parallel.pp, parallel.cp) == (1, 1, 1) and train.precision == "bf16"
            and train.fp8 is None and train.packed_gdn_metadata and not train.fused_gdn_input
        ):
            raise ValueError("packed_gdn_cuda_conv requires packed dense Qwen3.5/Qwen3.8 BF16 FSDP2 with host offsets and TP=PP=CP=1")
        if train.packed_gdn_metadata and not sft.packing:
            raise ValueError("packed_gdn_metadata requires packed SFT training")
        if type(train.fused_gdn_input) is not bool:
            raise ValueError("fused_gdn_input must be a boolean")
        if type(train.fused_language_absolute_rope) is not bool or train.fused_language_absolute_rope and not (
            model.is_dense and parallel.torch_fsdp2 and train.precision == "bf16" and train.fp8 is None
            and (parallel.tp, parallel.pp, parallel.cp) == (1, 1, 1) and sft.packing and data.precompute_mrope
        ):
            raise ValueError("Language partial mRoPE requires packed BF16 dense Qwen3.5/Qwen3.8 FSDP2 TP1/PP1/CP1 and prepared positions")
        if type(train.fused_vision_absolute_rope) is not bool or (train.fused_vision_absolute_rope and (
            model.text_only or train.precision != "bf16" or train.fp8 is not None
            or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1) or not sft.packing
        )):
            raise ValueError("Fused vision absolute RoPE requires packed BF16 VL Qwen3.5/Qwen3.8/Qwen4 TP1/PP1/CP1")
        if type(train.fla_grouped_value_heads) is not bool:
            raise ValueError("fla_grouped_value_heads must be a boolean")
        if train.fla_grouped_value_heads or (train.fused_gdn_input and model.is_dense):
            if (not model.is_dense or train.fp8 is not None or train.precision != "bf16"
                    or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1)
                    or train.gdn_kernel_backend not in (None, "fla", "transformer_engine")):
                raise ValueError("Dense GDN input optimization requires BF16 dense Qwen3.5/Qwen3.8 TP1/PP1/CP1 with FLA or TE")
        if train.fla_grouped_value_heads and train.gdn_kernel_backend == "transformer_engine":
            raise ValueError("Grouped FLA value heads require the FLA backend")
        if train.fla_grouped_value_heads and train.fused_gdn_input:
            raise ValueError("Choose grouped FLA heads or fused GDN input preparation")
        if train.gdn_kernel_backend is not None and (
            train.gdn_kernel_backend not in {"fla", "transformer_engine", "torch"} or not model.is_dense
        ):
            raise ValueError("gdn_kernel_backend selects dense Qwen3.5/Qwen3.8 Gated DeltaNet kernels")
        if type(train.gdn_flashqla) is not bool or train.gdn_flashqla and not (
            model.is_dense and not model.text_only and parallel.torch_fsdp2
            and (parallel.tp, parallel.pp, parallel.cp) == (1, 1, 1) and train.precision == "bf16"
            and train.fp8 is None and data.mode == "fixed" and sft.packing and sft.fixed_length_padding
            and train.gdn_kernel_backend == "transformer_engine"
            and not (train.fused_gdn_input or train.fla_grouped_value_heads)
        ):
            raise ValueError("gdn_flashqla requires fixed packed dense Qwen3.5/Qwen3.8 BF16 Torch FSDP2 with "
                             "unfused TE GDN and TP=PP=CP=1")
        if type(train.compile_vlm) is not bool or train.compile_vlm and not (
            model.is_dense and parallel.torch_fsdp2 and train.fp8 is None and train.precision == "bf16"
            and train.compile_static and train.compile_vision and not train.compile_vision_units
        ):
            raise ValueError("compile_vlm requires dense Qwen3.5/Qwen3.8 BF16 FSDP2 with static vision compilation")
        if type(train.compile_static) is not bool or train.compile_static and not (train.compile and sft.fixed_length_padding):
            raise ValueError("compile_static requires compile and fixed-length padding")
        limit = train.dynamo_recompile_limit
        if limit is not None and (
            type(limit) is not int or limit < 1 or not model.is_dense or train.fp8 is not None
            or not parallel.torch_fsdp2 or not train.compile_static
        ):
            raise ValueError("dynamo_recompile_limit requires a positive integer and static dense Qwen3.5/Qwen3.8 BF16 FSDP2")
        if type(train.compile_vision_units) is not bool or train.compile_vision_units and not (
            train.compile_static and train.compile_vision
        ):
            raise ValueError("compile_vision_units requires compile_vision and compile_static")
        if type(train.vision_layer_cudagraphs) is not bool or train.vision_layer_cudagraphs and not (
            not model.text_only and train.precision == "bf16" and train.fp8 is None
            and data.mode == "fixed" and parallel.torch_fsdp2 and parallel.pp == 1 and train.compile_vision_units
            and train.torch_fsdp2_vision_units and not train.torch_fsdp2_vision_stack and not train.compile_vlm
        ):
            raise ValueError("vision_layer_cudagraphs requires fixed BF16 VL training with PP1 and static per-layer vision FSDP2 units")
        if type(train.compile_vision) is not bool or (train.compile_vision and not train.compile):
            raise ValueError("compile_vision requires compile")
        if type(train.gdn_norm_fusion) is not bool or (train.gdn_norm_fusion and not model.is_dense):
            raise ValueError("gdn_norm_fusion requires dense Qwen3.5/Qwen3.8 training")
        if type(train.fused_residual_rmsnorm) is not bool or (train.fused_residual_rmsnorm and not model.is_dense):
            raise ValueError("fused_residual_rmsnorm requires dense Qwen3.5/Qwen3.8 training")
        if type(train.overlap_cpu_optimizer_d2h_h2d) is not bool:
            raise ValueError("overlap_cpu_optimizer_d2h_h2d must be a boolean")
        if train.overlap_cpu_optimizer_d2h_h2d and (not train.optimizer_cpu_offload or parallel.megatron_fsdp):
            raise ValueError("Overlapping CPU optimizer transfers requires the native hybrid optimizer")
        if parallel.torch_fsdp2 and train.optimizer_cpu_offload:
            raise ValueError("Torch FSDP2 uses its native optimizer shards")
        reshard_size = train.torch_fsdp2_forward_reshard_size
        copy_engine = train.torch_fsdp2_copy_engine_all_gather
        single_weight = train.torch_fsdp2_single_weight_all_gather
        if type(single_weight) is not bool or single_weight and not (
            model.is_dense and not model.text_only and parallel.torch_fsdp2 and train.precision == "bf16"
            and train.fp8 is None and (parallel.tp, parallel.pp, parallel.cp) == (1, 1, 1)
            and reshard_size is None and not copy_engine
        ):
            raise ValueError("Direct single-weight all-gather requires dense Qwen3.5/Qwen3.8 BF16 FSDP2 TP=PP=CP=1 and native collectives")
        if type(copy_engine) is not bool or (copy_engine and (
            not model.is_dense or not parallel.torch_fsdp2 or train.precision != "bf16" or train.fp8 is not None
            or (parallel.tp, parallel.pp, parallel.cp, parallel.ep, parallel.etp) != (1, 1, 1, 1, 1)
            or reshard_size is not None
        )):
            raise ValueError("Copy-engine all-gather requires dense Qwen3.5/Qwen3.8 BF16 Torch FSDP2 with DP-only sharding")
        slab_gather = train.torch_fsdp2_decoder_slab_all_gather
        if type(slab_gather) is not bool or slab_gather and not (
            model.is_qwen35 and not model.text_only and parallel.torch_fsdp2 and train.precision == "bf16"
            and train.fp8 is None and (parallel.tp, parallel.pp, parallel.cp, parallel.ep, parallel.etp) == (1, 1, 1, 1, 1)
            and data.mode == "fixed" and sft.packing and sft.fixed_length_padding and reshard_size is None
            and not (copy_engine or train.torch_fsdp2_accumulate_dense_layers
                or train.torch_fsdp2_forward_prefetch or train.torch_fsdp2_keep_params or train.compile_vlm)
        ):
            raise ValueError("Decoder slab all-gather requires the fixed Qwen3.5 BF16 native DP-only decoder schedule")
        if reshard_size is not None and (not parallel.torch_fsdp2 or type(reshard_size) is not int or reshard_size < 2):
            raise ValueError("Forward reshard size requires Torch FSDP2 and an integer of at least two")
        if type(train.torch_fsdp2_hybrid_shard) is not bool:
            raise ValueError("torch_fsdp2_hybrid_shard must be a boolean")
        if train.torch_fsdp2_hybrid_shard and (not parallel.torch_fsdp2 or model.is_dense or reshard_size is not None):
            raise ValueError("Hybrid sharding requires Qwen4 Torch FSDP2 with the default forward reshard policy")
        dense_shard = train.torch_fsdp2_dense_shard_size
        if dense_shard is not None:
            if type(dense_shard) is not int or dense_shard < 2:
                raise ValueError("Dense FSDP2 shard size must be an integer of at least two")
            if model.is_qwen4 and not (
                data.dialogue is not None and train.torch_fsdp2_hybrid_shard and dense_shard in (16, 32)
            ):
                raise ValueError("Qwen4 dense shard size requires dialogue HSDP and whole EP8 nodes (16 or 32 GPUs)")
            if (not (model.is_dense or model.is_qwen4) or not parallel.torch_fsdp2 or parallel.cp != 1
                    or train.precision != "bf16" or train.fp8 is not None or train.optimizer_cpu_offload
                    or reshard_size is not None or train.torch_fsdp2_keep_params):
                raise ValueError("Dense HSDP requires DP-only BF16 Torch FSDP2, a GPU optimizer and default resharding")
            if (train.dp_vocabulary_head or train.skip_masked_head_backward_unshard
                    or train.defer_output_backward_prefetch or train.torch_fsdp2_forward_prefetch
                    or train.torch_fsdp2_copy_engine_all_gather or train.torch_fsdp2_decoder_slab_all_gather
                    or train.torch_fsdp2_single_weight_all_gather or train.torch_fsdp2_vision_stack
                    or train.torch_fsdp2_accumulate_dense_layers or train.torch_fsdp2_accumulate_vision_layers
                    or train.torch_fsdp2_accumulate_output_layer or train.vision_layer_cudagraphs
                    or train.torch_fsdp2_bf16_adam_moments or train.torch_fsdp2_adam_master_remainders):
                raise ValueError("Dense HSDP requires the native FSDP2 wrapper schedule and standard GPU AdamW state")
        dense = train.torch_fsdp2_retain_dense_layers
        if type(dense) is not int or not 0 <= dense <= 40 or (dense and not train.torch_fsdp2_hybrid_shard):
            raise ValueError("Dense residency requires hybrid FSDP2 and zero to 40 decoder layers")
        accumulate_dense = train.torch_fsdp2_accumulate_dense_layers
        if type(accumulate_dense) is not int or not 0 <= accumulate_dense <= model.dense_positions or (
            accumulate_dense and (not model.is_dense or not parallel.torch_fsdp2 or train.fp8 is not None)
        ):
            raise ValueError("Dense gradient accumulation requires dense Qwen3.5/Qwen3.8 BF16 Torch FSDP2 "
                             f"and up to {model.dense_positions} sublayers")
        accumulate_output = train.torch_fsdp2_accumulate_output_layer
        if type(accumulate_output) is not bool or (accumulate_output and (
            not model.is_dense or not parallel.torch_fsdp2 or train.precision != "bf16" or train.fp8 is not None
        )):
            raise ValueError("Output layer accumulation requires dense Qwen3.5/Qwen3.8 BF16 Torch FSDP2")
        accumulate_vision = train.torch_fsdp2_accumulate_vision_layers
        if type(accumulate_vision) is not bool or (accumulate_vision and (
            not model.is_dense or model.text_only or not parallel.torch_fsdp2
            or not train.torch_fsdp2_vision_units or train.fp8 is not None
        )):
            raise ValueError("Vision gradient accumulation requires dense Qwen3.5/Qwen3.8 VL BF16 Torch FSDP2 vision units")
        retain_experts = train.torch_fsdp2_retain_expert_layers
        if type(retain_experts) is not int or not 0 <= retain_experts <= 40 or (
            retain_experts and (not parallel.torch_fsdp2 or model.is_dense)
        ):
            raise ValueError("Retaining expert weights requires Qwen4 Torch FSDP2 and zero to 40 layers")
        accumulate_experts = train.torch_fsdp2_accumulate_expert_gradients
        if type(accumulate_experts) is not bool or (accumulate_experts and not retain_experts):
            raise ValueError("Deferred expert gradient synchronization requires retained Torch FSDP2 expert layers")
        bf16_moments = train.torch_fsdp2_bf16_adam_moments
        remainders = train.torch_fsdp2_adam_master_remainders
        if type(bf16_moments) is not bool or type(remainders) is not bool:
            raise ValueError("BF16 Adam moments and Adam master remainders must be booleans")
        if (bf16_moments or remainders) and (
            not parallel.torch_fsdp2 or (model.is_dense and (
                train.precision != "bf16" or train.fp8 is not None
            ))
        ):
            raise ValueError("BF16 Adam moments and master remainders require Qwen4 or BF16 dense Qwen3.5/Qwen3.8 Torch FSDP2 "
                             "with GPU optimizer shards")
        prewarm = train.prewarm_fsdp2_scalar_collectives
        if type(prewarm) is not bool or (prewarm and (
            not parallel.torch_fsdp2 or train.fp8 is not None
        )):
            raise ValueError("Scalar collective prewarm requires BF16 Torch FSDP2 with GPU optimizer shards")
        forward_prefetch = train.torch_fsdp2_forward_prefetch
        if type(forward_prefetch) is not bool or (forward_prefetch and not parallel.torch_fsdp2):
            raise ValueError("Decoder forward prefetch requires Torch FSDP2")
        expert_prefetch = train.torch_fsdp2_expert_prefetch
        if type(expert_prefetch) is not bool or (expert_prefetch and (
            not model.is_qwen4 or not parallel.torch_fsdp2 or not train.torch_fsdp2_hybrid_shard
            or train.fp8 is not None or train.precision != "bf16" or forward_prefetch
        )):
            raise ValueError("Expert prefetch requires Qwen4 BF16 Torch FSDP2 HSDP without dense-only prefetch")
        defer_output = train.defer_output_backward_prefetch
        if type(defer_output) is not bool or (defer_output and (
            not model.is_dense or not parallel.torch_fsdp2 or train.fp8 is not None
            or not train.activation_recompute or train.decoder_recompute_layers == 0
        )):
            raise ValueError("defer_output_backward_prefetch requires dense Qwen3.5/Qwen3.8 BF16 Torch FSDP2 with decoder replay")
        keep_params = train.torch_fsdp2_keep_params
        if type(keep_params) is not bool or (keep_params and not parallel.torch_fsdp2):
            raise ValueError("Retained FSDP2 parameters require Torch FSDP2")
        vision_units = train.torch_fsdp2_vision_units
        if type(vision_units) is not bool or (not vision_units and not parallel.torch_fsdp2):
            raise ValueError("Vision FSDP2 units switch requires Torch FSDP2")
        if type(train.torch_fsdp2_vision_stack) is not bool or (train.torch_fsdp2_vision_stack and (
            not model.is_dense or model.text_only or not parallel.torch_fsdp2 or not vision_units
            or train.precision != "bf16" or train.fp8 is not None
        )):
            raise ValueError("Whole vision stack sharding requires dense Qwen3.5/Qwen3.8 VL BF16 Torch FSDP2 vision units")
        engram_prefetch = train.torch_fsdp2_engram_count_prefetch
        if type(engram_prefetch) is not bool or (engram_prefetch and (
            not parallel.torch_fsdp2 or model.is_dense or parallel.pp != 1 or parallel.cp != 1 or not sft.packing
        )):
            raise ValueError("Engram count prefetch requires packed Qwen4 Torch FSDP2 with PP=CP=1")
        if train.activation_recompute and model.trainable != "all":
            raise ValueError("Full-block activation recomputation requires trainable input embeddings")
        eager_layer = train.flash_next_eager_layer
        if eager_layer is not None and (
            type(eager_layer) is not int or not 0 <= eager_layer < 48 or eager_layer == 1
            or not model.is_flash_next or not train.activation_recompute or model.trainable != "all"
            or train.decoder_recompute_layers is not None or train.decoder_recompute_group_size is not None
        ):
            raise ValueError("flash_next_eager_layer requires Flash-Next activation recomputation and one non-PLE decoder index 0..47")
        retain_mlps = train.decoder_retain_mlp_layers
        positions = train.decoder_retain_mlp_positions
        if type(train.recompute_retained_ffn_norm) is not bool or (train.recompute_retained_ffn_norm and (
            not (retain_mlps or positions) or not model.is_dense or not parallel.torch_fsdp2 or parallel.tp != 1
            or train.precision != "bf16" or train.fp8 is not None
        )):
            raise ValueError("recompute_retained_ffn_norm requires retained dense Qwen3.5/Qwen3.8 BF16 TP1 Torch FSDP2 FFNs")
        if type(train.recompute_retained_swiglu) is not bool or (
            train.recompute_retained_swiglu and not (retain_mlps or positions)
        ):
            raise ValueError("recompute_retained_swiglu requires retained dense Qwen3.5/Qwen3.8 BF16 decoder FFNs")
        ffn_positions = range(1, model.dense_positions, 2)
        if (not isinstance(positions, tuple)
                or any(type(i) is not int or i not in ffn_positions for i in positions)
                or tuple(sorted(set(positions))) != positions or (positions and retain_mlps)):
            raise ValueError("decoder_retain_mlp_positions must be unique increasing odd positions "
                             f"1..{max(model.dense_positions - 1, 1)} without decoder_retain_mlp_layers")
        if type(train.reuse_terminal_mixer_output) is not bool or (train.reuse_terminal_mixer_output and (
            not model.is_dense or train.precision != "bf16" or train.fp8 is not None or not parallel.torch_fsdp2
            or (parallel.tp, parallel.cp, parallel.pp) != (1, 1, 1) or not train.fla_grouped_value_heads
            or not train.activation_recompute or train.decoder_retain_mlp_layers != model.dense_ffn_positions or not train.recompute_retained_swiglu
            or train.decoder_retain_mixer_positions or train.decoder_recompute_gdn_only
            or train.decoder_recompute_layers is not None or train.decoder_recompute_group_size is not None
        )):
            raise ValueError("reuse_terminal_mixer_output requires individually checkpointed dense Qwen3.5/Qwen3.8 BF16 mixers and all FFNs retained")
        core = train.gdn_core_recompute_positions
        gdn_positions = range(0, model.dense_positions, 2)
        if (type(core) is not tuple or any(type(i) is not int or i not in gdn_positions or i % 8 == 6 for i in core)
                or tuple(sorted(set(core))) != core):
            raise ValueError("gdn_core_recompute_positions must be unique increasing native GDN decoder positions")
        te_core = train.gdn_kernel_backend == "transformer_engine" and sft.packing and not train.fused_gdn_input
        if core and (not model.is_dense or train.precision != "bf16" or train.fp8 is not None
                or not parallel.torch_fsdp2 or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1)
                or not (train.fla_grouped_value_heads or te_core) or not train.activation_recompute
                or train.decoder_retain_mlp_layers != model.dense_ffn_positions or train.decoder_recompute_gdn_only
                or train.reuse_terminal_mixer_output or set(core).intersection(train.decoder_retain_mixer_positions)
                or set(core).intersection(train.gdn_input_replay_positions)):
            raise ValueError("gdn_core_recompute_positions requires dense Qwen3.5/Qwen3.8 BF16 FSDP2 TP1 mixers "
                             "with grouped FLA or packed unfused TE")
        attention_core = train.attention_core_recompute_positions
        attention_positions = range(6, model.dense_positions, 8)
        if (type(attention_core) is not tuple or any(type(i) is not int or i not in attention_positions
                                                     for i in attention_core)
                or tuple(sorted(set(attention_core))) != attention_core):
            raise ValueError("attention_core_recompute_positions must be unique increasing native full-attention positions")
        if attention_core and (
            not model.is_dense or train.precision != "bf16" or train.fp8 is not None or not sft.packing
            or not parallel.torch_fsdp2 or (parallel.tp, parallel.pp, parallel.cp) != (1, 1, 1)
            or not train.activation_recompute or train.decoder_retain_mlp_layers != model.dense_ffn_positions
            or train.reuse_terminal_mixer_output or set(attention_core).intersection(train.decoder_retain_mixer_positions)
        ):
            raise ValueError("attention_core_recompute_positions requires packed dense Qwen3.5/Qwen3.8 BF16 TP1/CP1/PP1 FSDP2 "
                             "and all FFNs retained")
        cached_gdn = train.gdn_input_replay_positions
        if (type(cached_gdn) is not tuple or any(type(i) is not int or i not in gdn_positions
                                                  or i % 8 == 6 for i in cached_gdn)
                or tuple(sorted(set(cached_gdn))) != cached_gdn):
            raise ValueError("gdn_input_replay_positions must be unique increasing native GDN decoder positions")
        if cached_gdn and (
            not model.is_dense or not train.fla_grouped_value_heads or not parallel.torch_fsdp2
            or not train.activation_recompute or train.decoder_recompute_gdn_only
            or train.decoder_recompute_layers is not None or train.decoder_recompute_group_size is not None
            or set(cached_gdn).intersection(train.decoder_retain_mixer_positions)
        ):
            raise ValueError("gdn_input_replay_positions requires checkpointed dense Qwen3.5/Qwen3.8 BF16 FSDP2 GVA mixers")
        mixers = train.decoder_retain_mixer_positions
        if (not isinstance(mixers, tuple) or any(type(i) is not int or i not in range(0, model.dense_positions, 2) for i in mixers)
                or tuple(sorted(set(mixers))) != mixers):
            raise ValueError("decoder_retain_mixer_positions must be unique increasing decoder mixer positions")
        if type(retain_mlps) is not int or not 0 <= retain_mlps <= model.dense_ffn_positions or ((retain_mlps or positions or mixers) and (
            not model.is_dense or not parallel.torch_fsdp2 or train.fp8 is not None or not train.activation_recompute
            or train.decoder_recompute_gdn_only or train.cache_mlp_fc2_replay
            or train.decoder_recompute_layers is not None or train.decoder_recompute_group_size is not None
        )):
            raise ValueError("decoder_retain_mlp_layers / decoder_retain_mlp_positions / decoder_retain_mixer_positions "
                             "require supported Hybrid positions "
                             "and dense Qwen3.5/Qwen3.8 BF16 FSDP2 with "
                             "per-layer activation recompute and no other language replay policy")
        if type(train.decoder_recompute_gdn_only) is not bool or (train.decoder_recompute_gdn_only and (
            not model.is_dense or not parallel.torch_fsdp2 or train.fp8 is not None
            or not train.activation_recompute or train.decoder_recompute_layers is not None
            or train.decoder_recompute_group_size is not None or train.cache_mlp_fc2_replay
        )):
            raise ValueError("decoder_recompute_gdn_only requires dense Qwen3.5/Qwen3.8 BF16 FSDP2 activation recomputation "
                             "without a decoder replay prefix, group size or cached MLP replay")
        vision_layers = train.vision_recompute_layers
        if vision_layers is not None and (
            model.text_only or train.fp8 is not None or train.precision != "bf16"
            or type(vision_layers) is not int or not 0 <= vision_layers <= 27
        ):
            raise ValueError("vision_recompute_layers requires BF16 VL training and 0 to 27 vision blocks")
        vision_group = train.vision_recompute_group_size
        if vision_group is not None and (
            type(vision_group) is not int or vision_group not in (1, 3, 9, 27)
            or not model.is_qwen35 or model.text_only or model.trainable != "all"
            or train.precision != "bf16" or train.fp8 is not None or train.fp8_param
            or not parallel.torch_fsdp2 or parallel.megatron_fsdp
            or (parallel.tp, parallel.pp, parallel.cp, parallel.ep, parallel.etp) != (1, 1, 1, 1, 1)
            or not train.activation_recompute or vision_layers is not None
            or not train.torch_fsdp2_vision_stack or not train.torch_fsdp2_accumulate_vision_layers
            or not data.balance_fixed_packs or not sft.packing or not sft.fixed_length_padding
            or train.global_batch_size != 32 or train.micro_batch_size != 1
            or train.optimizer_cpu_offload or train.vision_layer_cudagraphs or train.compile_vlm
        ):
            raise ValueError(
                "vision_recompute_group_size requires a divisor of 27 (1, 3, 9, 27) and Qwen3.5 BF16 "
                "full-parameter FSDP2 multimodal uniform vision recomputation with GA4/DP8 fixed-pack recipe"
            )
        layers = train.decoder_recompute_layers
        if layers is not None:
            max_layers = model.dense_positions if model.is_dense else 40
            if (
                not train.activation_recompute
                or type(layers) is not int or not 0 <= layers <= max_layers
            ):
                raise ValueError(
                    "decoder_recompute_layers requires Qwen3.5, Qwen3.8 or Qwen4 activation recomputation "
                    f"and 0 to {max_layers} decoder positions"
                )
        group_size = train.decoder_recompute_group_size
        max_group_layers = model.dense_positions if model.is_dense else 40
        if group_size is not None and (
            type(group_size) is not int or not 1 <= group_size <= max_group_layers
            or not train.activation_recompute
            or (layers is not None and (not model.is_dense or layers < group_size))
            or (model.is_dense and train.fp8 is not None)
        ):
            raise ValueError(
                "decoder_recompute_group_size requires full Qwen4 decoder recomputation with groups of 1 to 40, "
                "or BF16 dense Qwen3.5/Qwen3.8 decoder recomputation with groups fitting the replay prefix "
                f"(up to {max_group_layers} positions)"
            )
        if parallel.megatron_fsdp:
            if parallel.megatron_fsdp_version == 1:
                if not model.is_dense or parallel.tp not in (2, 4):
                    raise ValueError("The Megatron FSDP v1 recipe requires dense Qwen3.5/Qwen3.8 with TP=2 or TP=4")
                if train.optimizer_cpu_offload:
                    raise ValueError("Megatron FSDP v1 uses the native device optimizer")
            else:
                if parallel.tp != 1:
                    raise ValueError("Native Megatron FSDP v2 requires TP=1")
                if (model.trainable == "all") != train.optimizer_cpu_offload:
                    raise ValueError("Full Megatron FSDP SFT requires the CPU AdamW shard adapter")
        if (train.precision != "bf16" or train.micro_batch_size != 1
                or train.async_save or not train.strict_dataloader_state_load):
            raise ValueError("Training requires BF16, MBS=1 and strict synchronous checkpoints")
        if train.fp8 is not None and train.fp8 not in {"e4m3", "hybrid"}:
            raise ValueError("fp8 supports e4m3 or hybrid (e4m3 fwd / e5m2 bwd)")
        if train.fp8_recipe not in {"tensorwise", "blockwise", "delayed", "mxfp8"}:
            raise ValueError("Unsupported FP8 recipe")
        if type(train.fp8_param) is not bool or (train.fp8_param and train.fp8 is None):
            raise ValueError("fp8_param requires fp8")
        if (not 0 <= train.warmup_iters < train.train_iters or train.save_interval < 1
                or not 0 < train.min_lr <= train.lr or train.clip_grad <= 0):
            raise ValueError("Invalid training horizon, save interval or optimizer configuration")
        if train.lr_decay_iters is not None and (
            type(train.lr_decay_iters) is not int or not train.warmup_iters < train.lr_decay_iters <= train.train_iters
        ):
            raise ValueError("lr_decay_iters must be an integer after warmup and within the training horizon")
        if train.checkpoint_keep_last is not None and (
            type(train.checkpoint_keep_last) is not int or train.checkpoint_keep_last < 1
        ):
            raise ValueError("checkpoint_keep_last must be a positive integer")
        if train.checkpoint_keep_every is not None and (
            train.checkpoint_keep_last is None or type(train.checkpoint_keep_every) is not int
            or train.checkpoint_keep_every < train.save_interval or train.checkpoint_keep_every % train.save_interval
        ):
            raise ValueError("checkpoint_keep_every requires checkpoint_keep_last and a multiple of save_interval")
        if type(train.weight_decay_all_params) is not bool:
            raise ValueError("weight_decay_all_params must be boolean")
        if (train.weight_decay_all_params
                or any(getattr(train, name) is not None for name in DIALOGUE_OPTIMIZER_FIELDS[:-1])):
            if data.dialogue is None or not parallel.torch_fsdp2 or train.optimizer_cpu_offload:
                raise ValueError("Dialogue optimizer overrides require the external Torch FSDP2 GPU recipe")
            for name in ("vision_lr", "adam_beta1", "adam_beta2", "adam_eps", "weight_decay"):
                value = getattr(train, name)
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError(f"Invalid dialogue {name}")
            if train.vision_lr is not None and not 0 < train.vision_lr < train.lr:
                raise ValueError("Dialogue vision_lr must be positive and below the language lr")
            if any(beta is not None and not 0 <= beta < 1 for beta in (train.adam_beta1, train.adam_beta2)):
                raise ValueError("AdamW betas must be between zero (inclusive) and one")
            if (train.adam_eps is not None and train.adam_eps <= 0
                    or train.weight_decay is not None and train.weight_decay < 0
                    or train.weight_decay_all_params and train.weight_decay is None):
                raise ValueError("Invalid dialogue AdamW epsilon or weight decay")
            if train.lr_decay_style not in (None, "linear", "cosine"):
                raise ValueError("Dialogue LR style must be linear or cosine")
        if type(train.router_metrics_interval) is not int or train.router_metrics_interval < 0:
            raise ValueError("router_metrics_interval must be a nonnegative integer")


def _read_config(path: Path, ancestors: tuple[Path, ...] = ()) -> dict:
    path = path.resolve(strict=True)
    if path in ancestors:
        raise ValueError(f"TOML include cycle at {path}")
    document = tomllib.loads(path.read_text())
    sections = {}
    for include in document.pop("include", []):
        for name, values in _read_config(path.parent / include, (*ancestors, path)).items():
            sections.setdefault(name, {}).update(values)
    for name, values in document.items():
        sections.setdefault(name, {}).update(values)
    return sections


def load_run_settings(path: Path | str) -> RunSettings:
    sections = _read_config(Path(path))
    expected = {"data", "model", "sft", "parallel", "train"}
    if set(sections) != expected:
        raise ValueError(f"Expected TOML sections {sorted(expected)}")
    data = sections["data"]
    data["fixed_sources"] = tuple(data.get("fixed_sources", ()))
    if "dialogue" in data:
        data["dialogue"] = DialogueDataSettings(**data["dialogue"])
        # Dialogue releases use their own pinned Parquet manifests.
        for key, value in (
            ("manifest_toml", ""), ("expected_sources", 2), ("expected_ratio_sum", 5),
            ("manifest_sha256", ""), ("ordered_pairs_sha256", ""),
        ):
            data.setdefault(key, value)
    train = sections["train"]
    for key in ("decoder_retain_mlp_positions", "decoder_retain_mixer_positions", "gdn_input_replay_positions",
                "gdn_core_recompute_positions", "attention_core_recompute_positions"):
        if key in train:
            if not isinstance(train[key], list):
                raise ValueError(f"{key} must be an array")
            train[key] = tuple(train[key])
    settings = RunSettings(
        data=DataSettings(**data), model=ModelSettings(**sections["model"]),
        sft=SFTSettings(**sections["sft"]), parallel=ParallelSettings(**sections["parallel"]),
        train=TrainingSettings(**train),
    )
    settings.validate()
    return settings
