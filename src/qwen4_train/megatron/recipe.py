"""Assemble the Qwen4-MoE VL configuration before native distributed wrapping."""

from functools import partial
from pathlib import Path

import torch

from qwen4_train.assets import verify_model_assets
from qwen4_train.config import RunSettings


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


def build_recipe(
    settings: RunSettings, out: Path, *, init: Path | None = None,
    resume_checkpoint: Path | None = None, resume_iteration: int | None = None,
    stop_iteration: int | None = None,
):
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.common.recipes.common import _pretrain_common
    from megatron.training.config import DataloaderConfig, TokenizerConfig

    from qwen4_train.megatron.provider import Action58DatasetConfig

    settings.validate()
    if (resume_checkpoint is None) != (resume_iteration is None) or (init is not None and resume_checkpoint is not None):
        raise ValueError("Resume requires a validated checkpoint path and iteration, and excludes fresh initialization")
    model_path = Path(settings.model.hf_path).resolve(strict=True)
    verify_model_assets(model_path)
    cfg = _pretrain_common()
    model = AutoBridge.from_hf_pretrained(model_path, text_only=False, local_files_only=True).get_model_config()
    transformer = model.transformer
    if (
        model.get_builder_cls().__name__ != "Qwen4ExpVLModelBuilder" or not model.vision_config
        or model.vocab_size != 248_320 or transformer.num_layers != 40
        or transformer.num_moe_experts != 256 or transformer.moe_router_topk != 8
        or not transformer.mrope_section or tuple(transformer.ple_layer_ids) != (2,)
    ):
        raise ValueError("Bridge did not select the pinned full Qwen4-35B-A3B architecture")
    cfg.model = model
    cfg.model.seq_length = settings.sft.sequence_length
    if settings.model.trainable == "all":
        from .ep_ngram import enable_full_sft

        cfg.model.pre_wrap_hooks.append(enable_full_sft)
    else:
        cfg.model.pre_wrap_hooks.append(keep_last_block)
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = settings.parallel.tp
    transformer.pipeline_model_parallel_size = settings.parallel.pp
    transformer.context_parallel_size = settings.parallel.cp
    transformer.expert_model_parallel_size = settings.parallel.ep
    transformer.expert_tensor_parallel_size = settings.parallel.etp
    transformer.sequence_parallel = settings.parallel.tp > 1
    transformer.variable_seq_lengths = not settings.sft.fixed_length_padding
    # The pinned builder constructs EP row shards only in its frozen layout.
    # enable_full_sft attaches the differentiable lookup before DDP.
    transformer.ple_freeze_ngram_embeddings = True
    transformer.ple_embedding_sharding = "ep"
    transformer.calculate_per_token_loss = True
    transformer.moe_router_load_balancing_type = "none"
    transformer.moe_aux_loss_coeff = 0.0
    transformer.moe_expert_capacity_factor = None

    cfg.data.dataset = Action58DatasetConfig(settings=settings)
    cfg.data.dataloader = DataloaderConfig(
        dataloader_type="external", data_sharding=False, num_workers=0,
        dataloader_save=str(out / "dataloader"), dataloader_load=str(out / "dataloader"),
        strict_dataloader_state_load=True,
    )
    cfg.tokenizer = TokenizerConfig(
        tokenizer_type="HuggingFaceTokenizer", tokenizer_model=str(model_path),
        trust_remote_code=True, tokenizer_hf_no_use_fast=True, vocab_size=model.vocab_size,
    )
    train = settings.train
    if train.te_fused_cross_entropy:
        transformer.cross_entropy_loss_fusion = True
        transformer.cross_entropy_fusion_impl = "te"
    if train.activation_recompute:
        from .recompute import enable_activation_recompute

        cfg.model.pre_wrap_hooks.append(enable_activation_recompute)
    if settings.sft.packing:
        from .qsa import enable_action58_packed_qsa

        cfg.model.pre_wrap_hooks.append(enable_action58_packed_qsa)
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
            cfg.optimizer.optimizer_offload_fraction = 1.0
            cfg.optimizer.overlap_cpu_optimizer_d2h_h2d = train.overlap_cpu_optimizer_d2h_h2d
        # Return unused activation-cache blocks before the CPU update, so
        # NCCL can allocate its device buffers outside PyTorch's allocator.
        cfg.train.empty_unused_memory_level = 1
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.scheduler.lr_warmup_iters = train.warmup_iters
    cfg.scheduler.lr_decay_iters = train.train_iters
    cfg.rerun_state_machine.rerun_mode = "disabled"
    cfg.logger.log_interval = 1
    cfg.logger.tensorboard_dir = None

    checkpoint_dir = str(out / "checkpoints")
    cfg.checkpoint.save = checkpoint_dir
    cfg.checkpoint.save_interval = train.save_interval
    cfg.checkpoint.async_save = False
    cfg.checkpoint.exit_on_missing_checkpoint = True
    cfg.checkpoint.use_tokenizer_model_from_checkpoint_args = False
    cfg.checkpoint.pretrained_checkpoint = str(init) if init is not None else None
    cfg.checkpoint.load = str(resume_checkpoint) if resume_checkpoint is not None else None
    cfg.checkpoint.ckpt_step = resume_iteration
    if settings.parallel.megatron_fsdp:
        from .fsdp import prepare_fsdp_model

        full = settings.model.trainable == "all"
        cfg.model.pre_wrap_hooks.append(partial(prepare_fsdp_model, init=init, trainable_engram=full))
        transformer.perform_initialization = False
        cfg.ddp.use_megatron_fsdp = True
        cfg.ddp.megatron_fsdp_version = 2
        cfg.optimizer.use_distributed_optimizer = False
        cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
        cfg.ddp.expert_data_parallel_sharding_strategy = "optim_grads_params"
        if full:
            cfg.ddp.megatron_fsdp_main_params_dtype = torch.bfloat16
        cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
        cfg.checkpoint.ckpt_format = "fsdp_dtensor"
        cfg.checkpoint.pretrained_checkpoint = None
    if train.compile:
        from .compile import compile_model

        cfg.model.pre_wrap_hooks.append(compile_model)
    return cfg
