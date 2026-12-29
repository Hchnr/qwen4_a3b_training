"""Assemble the pinned Qwen VL configuration before native distributed wrapping."""

from functools import partial
from pathlib import Path

import torch

from qwen_sft.assets import model_spec, verify_model_assets
from qwen_sft.config import RunSettings

# Fresh import replay compares all BF16 source bytes before wrapping; slow
# shared storage can leave peers in a collective for much longer than the
# upstream ten-minute default. Separate job and progress monitors still apply.
FLASH_NEXT_DISTRIBUTED_TIMEOUT_MINUTES = 24 * 60
FLASH_NEXT_DISTRIBUTED_TIMEOUT_SECONDS_AFTER_INIT = 6 * 60 * 60


def freeze_unused_vision(models):
    for model in models:
        model.vision_model.requires_grad_(False)
    return models


def keep_last_block(models):
    if len(models) != 1:
        raise ValueError("Expected one complete Qwen4 VL stage")
    model = models[0]
    decoder = model.language_model.decoder
    block = decoder.layers[-1]
    if len(decoder.layers) != 40 or getattr(block, "layer_number", 40) != 40:
        raise ValueError("Unexpected Qwen4 global decoder layer numbering")
    trainable = {
        id(param) for name, param in block.named_parameters()
        if param.requires_grad and "indexer" not in name.split(".")
    }
    trainable.update(id(param) for param in decoder.final_norm.parameters() if param.requires_grad)
    if not trainable:
        raise RuntimeError("Qwen4 last-block recipe selected no trainable parameters")
    for param in model.parameters():
        param.requires_grad_(id(param) in trainable)
    return models


def _validate_flash_next_architecture(model) -> None:
    """Validate the pinned Bridge description before installing any training hooks."""
    t = model.transformer
    actual = {
        "builder": model.get_builder_cls().__name__,
        "vocab_size": model.vocab_size,
        "vision_depth": model.vision_config.get("depth") if model.vision_config else None,
        "layers": t.num_layers,
        "hidden": t.hidden_size,
        "attention_heads": t.num_attention_heads,
        "query_groups": t.num_query_groups,
        "kv_channels": t.kv_channels,
        "experts": t.num_moe_experts,
        "topk": t.moe_router_topk,
        "expert_width": t.moe_ffn_hidden_size,
        "shared_width": t.moe_shared_expert_intermediate_size,
        "mhc_streams": t.mhc_num_residual_streams,
        "mhc_rank": t.mhc_gated_residual_rank,
        "mhc_variant": t.mhc_variant,
        "core_mhc": t.enable_mhc_connections,
        "ple_layers": tuple(t.ple_layer_ids or ()),
        "index_heads": t.qsa_indexer_n_heads,
        "index_kv_heads": t.qsa_indexer_kv_heads,
        "index_head_dim": t.qsa_indexer_head_dim,
        "index_budget": t.qsa_indexer_budget,
        "index_compress_ratio": t.qsa_indexer_compress_ratio,
        "native_mtp_layers": t.mtp_num_layers,
        "tied_embeddings": model.share_embeddings_and_output_weights,
    }
    expected = {
        "builder": "Qwen4ExpVLModelBuilder", "vocab_size": 248320, "vision_depth": 27,
        "layers": 48, "hidden": 2560, "attention_heads": 24, "query_groups": 2,
        "kv_channels": 256, "experts": 512, "topk": 10, "expert_width": 640,
        "shared_width": 640, "mhc_streams": 4, "mhc_rank": 320,
        "mhc_variant": "gated_residual", "core_mhc": False, "ple_layers": (2,),
        "index_heads": 4, "index_kv_heads": 1, "index_head_dim": 128,
        "index_budget": 2048, "index_compress_ratio": 4, "native_mtp_layers": None,
        "tied_embeddings": False,
    }
    bad = {key: (actual[key], value) for key, value in expected.items() if actual[key] != value}
    frequency = t.linear_attention_freq
    if isinstance(frequency, int) and not isinstance(frequency, bool) and frequency > 0:
        frequency = [int((i + 1) % frequency != 0) for i in range(48)]
    if frequency != [1, 1, 1, 0] * 12:
        bad["linear_attention_freq"] = (frequency, [1, 1, 1, 0] * 12)
    if not t.mrope_section:
        bad["mrope_section"] = (t.mrope_section, "nonempty")
    if bad:
        raise ValueError(f"Bridge selected an unexpected Flash-Next architecture: {bad}")


def _configure_architecture(model, settings: RunSettings) -> None:
    transformer = model.transformer
    builder = model.get_builder_cls().__name__
    if not model.vision_config or model.vocab_size != 248_320 or not transformer.mrope_section:
        raise ValueError("Bridge did not select the pinned multimodal architecture")
    if settings.model.is_flash_next:
        _validate_flash_next_architecture(model)
        raise NotImplementedError(
            "Flash-Next training is not implemented: project MTP, QSA indexer loss and "
            "trainable Engram integration must be completed and validated before training"
        )
    if settings.model.is_dense:
        spec = model_spec(settings.model.hf_revision)
        if (builder != "Qwen35VLModelBuilder" or transformer.num_moe_experts is not None
                or transformer.num_layers != spec.megatron_layers or transformer.hidden_size != spec.hidden_size
                or (transformer.num_attention_heads, transformer.num_query_groups)
                != (spec.attention_heads, spec.query_groups)):
            raise ValueError(f"Bridge did not select the pinned {spec.name} architecture")
        # Bridge counts each HF block as a mixer followed by a feed-forward
        # position. Drop the auxiliary prediction stack for Action58 SFT.
        model.hybrid_layer_pattern = model.hybrid_layer_pattern.partition("/")[0]
        transformer.mtp_num_layers = None
        model.freeze_language_model = False
        model.freeze_vision_model = False
        model.freeze_vision_projection = False
        if settings.train.activation_recompute:
            transformer.recompute_granularity = model.vision_recompute_granularity = "full"
            transformer.recompute_method = model.vision_recompute_method = "uniform"
            transformer.recompute_num_layers = model.vision_recompute_num_layers = 1
        if settings.train.gdn_kernel_backend is not None:
            transformer.gdn_kernel_backend = settings.train.gdn_kernel_backend
        if settings.train.gdn_norm_fusion:
            transformer.gdn_gated_output_norm_fusion = True
        if settings.train.fused_residual_rmsnorm:
            transformer.fused_residual_rmsnorm = True
        return

    if (builder != "Qwen4ExpVLModelBuilder" or transformer.num_layers != 40
            or transformer.num_moe_experts != 256 or transformer.moe_router_topk != 8
            or tuple(transformer.ple_layer_ids) != (2,)):
        raise ValueError("Bridge did not select the pinned Qwen4-35B-A3B architecture")
    if settings.model.trainable == "all":
        from .ep_ngram import enable_full_sft

        model.pre_wrap_hooks.append(partial(enable_full_sft, fused_wgrad=settings.train.fused_wgrad))
        if settings.model.text_only:
            model.pre_wrap_hooks.append(freeze_unused_vision)
        if settings.train.torch_fsdp2_engram_count_prefetch:
            from .ep_ngram import prefetch_engram_counts

            model.pre_wrap_hooks.append(prefetch_engram_counts)
        if settings.train.host_engram and not settings.parallel.megatron_fsdp:
            from .host_engram import enable_host_engram

            model.pre_wrap_hooks.append(enable_host_engram)
    else:
        model.pre_wrap_hooks.append(keep_last_block)
    # The pinned builder uses its EP row class. The training wrapper can
    # supply WORLD to that constructor before enable_full_sft attaches gradients.
    transformer.ple_freeze_ngram_embeddings = True
    transformer.ple_embedding_sharding = "ep"
    transformer.moe_router_load_balancing_type = "none"
    transformer.moe_aux_loss_coeff = 0.0
    transformer.moe_expert_capacity_factor = None
    if settings.train.activation_recompute:
        from .recompute import enable_activation_recompute

        model.pre_wrap_hooks.append(partial(
            enable_activation_recompute, decoder_layers=settings.train.decoder_recompute_layers,
            decoder_group_size=settings.train.decoder_recompute_group_size,
        ))
    if settings.sft.packing:
        from .qsa import enable_action58_packed_qsa

        model.pre_wrap_hooks.append(enable_action58_packed_qsa)
    if settings.train.supervised_output:
        from .supervised_output import enable_supervised_output

        model.pre_wrap_hooks.append(enable_supervised_output)
    if settings.train.packed_gdn_metadata:
        from .packed_gdn import enable_packed_gdn_metadata

        model.pre_wrap_hooks.append(enable_packed_gdn_metadata)


def build_recipe(
    settings: RunSettings, out: Path, *, init: Path | None = None,
    resume_checkpoint: Path | None = None, resume_iteration: int | None = None,
    stop_iteration: int | None = None, import_proof: Path | None = None,
    validate_only: bool = False,
):
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.common.recipes.common import _pretrain_common
    from megatron.training.config import DataloaderConfig, TokenizerConfig

    from qwen_sft.megatron.provider import Action58DatasetConfig

    settings.validate()
    if (resume_checkpoint is None) != (resume_iteration is None) or (init is not None and resume_checkpoint is not None):
        raise ValueError("Resume requires a validated checkpoint path and iteration, and excludes fresh initialization")
    model_path = Path(settings.model.hf_path).resolve(strict=True)
    verify_model_assets(model_path, settings.model.hf_revision)
    cfg = _pretrain_common()
    dense = settings.model.is_dense
    model = AutoBridge.from_hf_pretrained(
        model_path, text_only=False, local_files_only=True, trust_remote_code=not dense,
    ).get_model_config()
    if settings.model.is_flash_next:
        from .flash_next.setup import prepare_flash_next_training_config

        cfg.dist.distributed_timeout_minutes = FLASH_NEXT_DISTRIBUTED_TIMEOUT_MINUTES
        cfg.dist.distributed_timeout_seconds_after_init = FLASH_NEXT_DISTRIBUTED_TIMEOUT_SECONDS_AFTER_INIT
        if not settings.model.freeze_ngram_embeddings:
            raise ValueError('Flash-Next production training currently requires the frozen Engram mode')
        if not validate_only and init is not None and import_proof is None:
            raise ValueError('Flash-Next fresh training requires an independent import proof')
        if validate_only and (init is not None or resume_checkpoint is not None or import_proof is not None):
            raise ValueError('validation-only setup cannot load a checkpoint')
        model = prepare_flash_next_training_config(
            model, settings, init=Path('/validation-only') if validate_only else init,
            resume_checkpoint=resume_checkpoint, import_proof=import_proof,
            dedicated_frozen_lookup_group=True,
        )
    else:
        if import_proof is not None:
            raise ValueError('import proof is only supported for Flash-Next')
        _configure_architecture(model, settings)
    transformer = model.transformer
    cfg.model = model
    cfg.model.seq_length = settings.sft.sequence_length
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    if settings.train.fp8 is not None:
        transformer.fp8 = settings.train.fp8
        transformer.fp8_recipe = settings.train.fp8_recipe
        transformer.fp8_param = settings.train.fp8_param
    transformer.tensor_model_parallel_size = settings.parallel.tp
    transformer.pipeline_model_parallel_size = settings.parallel.pp
    transformer.context_parallel_size = settings.parallel.cp
    transformer.expert_model_parallel_size = settings.parallel.ep
    transformer.expert_tensor_parallel_size = settings.parallel.etp
    transformer.sequence_parallel = settings.parallel.tp > 1
    transformer.variable_seq_lengths = not settings.sft.fixed_length_padding
    transformer.calculate_per_token_loss = True
    if settings.train.fused_wgrad:
        transformer.gradient_accumulation_fusion = True
    if settings.train.moe_use_grouped_tensor:
        transformer.moe_use_grouped_tensor = True
    if settings.train.fused_expert_activation:
        transformer.bias_activation_fusion = True
    if settings.train.fused_gdn_input:
        from megatron.core.fusions.fused_pre_gated_delta_rule import causal_conv1d_bwd_function

        if causal_conv1d_bwd_function is None:
            raise RuntimeError("fused_gdn_input requires causal-conv1d built for the training Torch and CUDA")
        transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.overlap_dispatch_backward_with_experts_wgrad = settings.train.overlap_expert_wgrad
    if settings.train.overlap_shared_expert:
        transformer.moe_shared_expert_overlap = True
    backend = settings.train.moe_flex_dispatcher
    if backend is not None:
        from megatron.core.transformer.moe.fused_a2a import HAVE_DEEP_EP, HAVE_HYBRIDEP, HAVE_TE_EP

        if backend == "ncclep":
            import transformer_engine_torch

            if not HAVE_TE_EP or not hasattr(transformer_engine_torch, "ep_initialize"):
                raise RuntimeError("NCCL expert dispatch requires Transformer Engine built with NCCL EP")
            from transformer_engine.pytorch.ep import _check_nccl_runtime_version

            _check_nccl_runtime_version()
        elif backend == "hybridep":
            from megatron.core.transformer.moe.token_dispatcher import HYBRIDEP_TOKEN_ALIGNMENT

            if not HAVE_HYBRIDEP:
                raise RuntimeError("HybridEP expert dispatch requires the native HybridEP extension")
            if settings.sft.sequence_length // settings.parallel.tp % HYBRIDEP_TOKEN_ALIGNMENT:
                raise ValueError("The local packed sequence length is not aligned for HybridEP")
            transformer.moe_hybridep_routing_map_mode = "indices" if settings.train.hybridep_indices else "bool"
            if settings.train.moe_router_fusion:
                transformer.moe_router_fusion = True
            transformer.moe_permute_fusion_into_hybridep = not settings.train.hybridep_separate_permute
            transformer.moe_permute_fusion = False
        elif not HAVE_DEEP_EP:
            raise RuntimeError("DeepEP expert dispatch requires the native DeepEP v1 extension")
        transformer.moe_token_dispatcher_type = "flex"
        transformer.moe_flex_dispatcher_backend = backend
        transformer.max_seq_length_per_sample = settings.sft.sequence_length

    cfg.data.dataset = Action58DatasetConfig(settings=settings)
    cfg.data.dataloader = DataloaderConfig(
        dataloader_type="external", data_sharding=False, num_workers=0,
        dataloader_save=str(out / "dataloader"), dataloader_load=str(out / "dataloader"),
        strict_dataloader_state_load=True,
    )
    cfg.tokenizer = TokenizerConfig(
        tokenizer_type="HuggingFaceTokenizer", tokenizer_model=str(model_path),
        trust_remote_code=not dense, tokenizer_hf_no_use_fast=not dense, vocab_size=model.vocab_size,
    )
    train = settings.train
    if train.te_fused_cross_entropy:
        transformer.cross_entropy_loss_fusion = True
        transformer.cross_entropy_fusion_impl = "te"
    cfg.train.train_iters = train.train_iters
    cfg.train.micro_batch_size = train.micro_batch_size
    cfg.train.global_batch_size = train.global_batch_size
    # exit_interval is checked after the committed step; train_iters and LR horizon stay fixed.
    cfg.train.exit_interval = stop_iteration
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = train.train_iters + 1
    cfg.rng.seed = settings.data.seed
    cfg.optimizer.lr = train.lr
    cfg.optimizer.min_lr = train.min_lr
    cfg.optimizer.clip_grad = train.clip_grad
    cfg.optimizer.overlap_param_gather = False
    if train.optimizer_cpu_offload:
        cfg.optimizer.use_precision_aware_optimizer = True
        if not settings.parallel.megatron_fsdp:
            cfg.optimizer.optimizer_cpu_offload = True
            cfg.optimizer.optimizer_offload_fraction = train.optimizer_offload_fraction
            cfg.optimizer.overlap_cpu_optimizer_d2h_h2d = train.overlap_cpu_optimizer_d2h_h2d
        # Return unused activation-cache blocks before the CPU update, so
        # NCCL can allocate its device buffers outside PyTorch's allocator.
        cfg.train.empty_unused_memory_level = int(train.optimizer_release_cache)
    cfg.ddp.overlap_grad_reduce = False
    if train.flash_fsdp_prefetch_elements is not None:
        # MFSDP v2 consumes this as a forward/backward successor budget in
        # parameter elements; whole units may exceed it.
        cfg.ddp.suggested_communication_unit_size = train.flash_fsdp_prefetch_elements
    cfg.ddp.average_in_collective = False
    cfg.scheduler.lr_warmup_iters = train.warmup_iters
    cfg.scheduler.lr_decay_iters = train.train_iters
    cfg.rerun_state_machine.rerun_mode = "disabled"
    cfg.logger.log_interval = 1
    cfg.logger.tensorboard_dir = None
    if settings.model.is_flash_next:
        # Megatron's generic model FLOP estimate omits Flash-Next components.
        cfg.logger.log_throughput = False
        cfg.logger.log_throughput_to_tensorboard = False

    checkpoint_dir = str(out / "checkpoints")
    cfg.checkpoint.save = checkpoint_dir
    cfg.checkpoint.save_interval = train.save_interval
    cfg.checkpoint.async_save = False
    cfg.checkpoint.exit_on_missing_checkpoint = True
    cfg.checkpoint.use_tokenizer_model_from_checkpoint_args = False
    cfg.checkpoint.pretrained_checkpoint = str(init) if init is not None else None
    cfg.checkpoint.load = str(resume_checkpoint) if resume_checkpoint is not None else None
    cfg.checkpoint.ckpt_step = resume_iteration
    if settings.parallel.megatron_fsdp or settings.parallel.torch_fsdp2:
        if not settings.model.is_flash_next:
            from .fsdp import prepare_fsdp_model

            cfg.model.pre_wrap_hooks.append(partial(
                prepare_fsdp_model, init=init, has_engram=not dense,
                trainable_engram=settings.model.trainable == "all" and not dense,
                host_engram=train.host_engram,
            ))
        transformer.perform_initialization = False
        cfg.optimizer.use_distributed_optimizer = False
        cfg.checkpoint.pretrained_checkpoint = None
    if settings.parallel.megatron_fsdp:
        cfg.ddp.use_megatron_fsdp = True
        cfg.ddp.megatron_fsdp_version = settings.parallel.megatron_fsdp_version
        cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
        cfg.ddp.expert_data_parallel_sharding_strategy = "optim_grads_params"
        if cfg.ddp.megatron_fsdp_version == 1:
            # V1 exposes GPU FP32 optimizer shards through DistributedOptimizer.
            # Its wrapper enables parameter-gather and gradient-reduction overlap.
            cfg.optimizer.use_distributed_optimizer = True
            cfg.ddp.megatron_fsdp_main_params_dtype = torch.float32
        elif settings.model.trainable == "all":
            cfg.ddp.megatron_fsdp_main_params_dtype = torch.bfloat16
        cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
        cfg.checkpoint.ckpt_format = "fsdp_dtensor"
        if train.flash_streaming_dcp:
            from megatron.training import checkpointing
            from megatron.training.config.instantiate_utils import target_allowlist
            from .flash_next.streaming_dcp import _validate_pinned

            _validate_pinned(checkpointing)
            manager = 'qwen_sft.megatron.flash_next.streaming_dcp.StreamingCheckpointManager'
            target_allowlist.add_exact(manager)
            cfg.checkpoint.custom_manager_class = manager
    if settings.parallel.torch_fsdp2:
        from megatron.core.distributed import TorchFullyShardedDataParallelConfig

        from .fsdp import configure_qwen4_torch_fsdp2_config, configure_torch_fsdp2_units

        cfg.model.pre_wrap_hooks.append(
            configure_torch_fsdp2_units if train.torch_fsdp2_vision_units
            else partial(configure_torch_fsdp2_units, vision_units=False)
        )
        transformer.gradient_accumulation_fusion = False
        cfg.ddp = TorchFullyShardedDataParallelConfig(
            reshard_after_forward=(
                False if train.torch_fsdp2_keep_params else (train.torch_fsdp2_forward_reshard_size or True)
            ),
            check_for_nan_in_grad=True,
        )
        cfg.checkpoint.ckpt_format = "torch_dcp"
        if not dense:
            cfg = configure_qwen4_torch_fsdp2_config(cfg)
    if train.compile:
        from .compile import compile_model

        compile_kwargs = {"vision": train.compile_vision}
        if settings.parallel.torch_fsdp2 and not dense:
            compiler = partial(compile_model, dynamic=False, **compile_kwargs)
        else:
            compiler = partial(compile_model, **compile_kwargs)
        cfg.model.pre_wrap_hooks.append(compiler)
    return cfg
