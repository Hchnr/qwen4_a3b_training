"""Load Bridge weights and route optimizer ownership through native Megatron FSDP."""

from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import fields, replace
from functools import partial
from inspect import signature
import os
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Shard


def _drop_absent_legacy_args(state_dict, reader):
    path = getattr(reader, "path", None)
    if ("args" in state_dict and state_dict["args"] is None and path is not None
            and (Path(path) / "run_config.yaml").is_file()
            and "args" not in reader.read_metadata().state_dict_metadata):
        del state_dict["args"]


def _load_fsdp_metadata(load, state_dict, *args, checkpoint_id=None, **kwargs):
    # Native config runs save run_config.yaml instead of a CLI args namespace.
    if (checkpoint_id is not None and state_dict.keys() in (
            {"args", "iteration"}, {"args", "iteration", "checkpoint_version"},
    ) and all(value is None for value in state_dict.values())):
        _drop_absent_legacy_args(state_dict, dcp.FileSystemReader(checkpoint_id))
    return load(state_dict, *args, checkpoint_id=checkpoint_id, **kwargs)


def _load_torch_fsdp2_state(load, state_dict, storage_reader, *args, **kwargs):
    # The torch_dcp full resume template also requests the legacy CLI args.
    # Leave every model, optimizer and RNG entry subject to strict loading.
    if {"model", "iteration", "checkpoint_version"} <= state_dict.keys():
        _drop_absent_legacy_args(state_dict, storage_reader)
    return load(state_dict, storage_reader, *args, **kwargs)


@contextmanager
def _dense_dialogue_adam_resume():
    """Build the native single-owner BF16 Adam template for torch DCP."""
    from megatron.core.optimizer.optimizer import ChainedOptimizer, Float16OptimizerWithFloat16Params

    save = ChainedOptimizer.state_dict
    restore = ChainedOptimizer.load_state_dict

    def state_dict(chain, is_loading=False):
        if not is_loading:
            return save(chain)
        # The pinned ChainedOptimizer unwraps its only child on save but
        # doesn't forward is_loading. Without it the lazy Adam slots are empty.
        parts = chain.chained_optimizers
        if (len(parts) != 1 or not isinstance(parts[0], Float16OptimizerWithFloat16Params)
                or parts[0].is_stub_optimizer):
            raise ValueError("Dense dialogue DCP requires a single BF16 Adam owner")
        template = parts[0].state_dict(is_loading=True)
        for group in template["optimizer"]["param_groups"]:
            # FusedAdam creates this key on the first update. DCP only reads
            # requested keys. Preserve the saved step even after skipped updates.
            group.setdefault("step", -1)
        return template

    def load_state_dict(chain, state_dict):
        groups = state_dict["optimizer"]["param_groups"]
        slots = state_dict["optimizer"]["state"]
        steps = [int(group["step"]) for group in groups]
        sizes = [len(group["params"]) for group in groups]
        if (not steps or min(steps) < 0 or len(slots) != sum(sizes)
                or any(not {"exp_avg", "exp_avg_sq"} <= slot.keys() for slot in slots.values())):
            raise ValueError("Incomplete dense dialogue Adam checkpoint")
        result = restore(chain, state_dict)
        if [int(group["step"]) for group in chain.param_groups] != steps:
            raise ValueError("FusedAdam step counters changed during restore")
        if os.environ.get("RANK", "0") == "0":
            print(f"Restored dense dialogue Adam steps={steps}, parameters={sizes}, "
                  f"moment pairs={len(slots)}", flush=True)
        return result

    with (patch.object(ChainedOptimizer, "state_dict", state_dict),
          patch.object(ChainedOptimizer, "load_state_dict", load_state_dict)):
        yield


def _validate_decoder_slab_checkpoint(enabled, checkpoint):
    if enabled and (checkpoint.save or checkpoint.load):
        raise ValueError("Decoder slab all-gather requires checkpoint save and resume to be disabled")


def pretrain_fsdp(config, forward_step, *, callbacks):
    """Launch native training with the Action58 provider and FSDP checkpoint format."""
    from megatron.core.enums import ModelType
    from megatron.training.datasets import providers
    from megatron.training.datasets.base import get_dataset_provider
    from megatron.training.global_vars import set_run_config
    from megatron.training.training import pretrain

    # The convenience API currently accepts torch_dist only. The native loop
    # also supports fsdp_dtensor and torch_dcp with the external data provider.
    config.validate()
    set_run_config(config)
    provider = partial(
        providers.call_dataset_provider,
        provider=get_dataset_provider(config.data.dataset),
        data_config=config.data,
        built_on_rank=providers.is_dataset_built_on_rank,
    )
    provider.is_distributed = True
    settings = config.data.dataset.settings
    diagnostic = getattr(config.data.dataset._runtime, '_memory_diagnostic', None)
    if diagnostic is not None:
        from .flash_next.memory_diagnostic import MemoryDiagnostic

        if not isinstance(diagnostic, MemoryDiagnostic):
            raise ValueError('invalid memory diagnostic policy')
        diagnostic.validate_runtime(config, callbacks)
    torch_fsdp2_qwen4 = settings.parallel.torch_fsdp2 and not settings.model.is_dense
    _validate_decoder_slab_checkpoint(settings.train.torch_fsdp2_decoder_slab_all_gather, config.checkpoint)
    qwen4_dialogue_checkpoint = (
        torch_fsdp2_qwen4 and settings.model.is_qwen4 and settings.data.dialogue is not None
        and (config.checkpoint.save or config.checkpoint.load)
    )
    if torch_fsdp2_qwen4 and (config.checkpoint.save or config.checkpoint.load) and not qwen4_dialogue_checkpoint:
        raise ValueError("Qwen4 Torch FSDP2 benchmarking requires fresh initialization and --no-checkpoint")
    if qwen4_dialogue_checkpoint and (
        config.checkpoint.ckpt_format != "torch_dcp" or config.checkpoint.async_save
        or not config.checkpoint.save_optim or not config.checkpoint.save_rng
        or not config.checkpoint.save_rng_state_per_dp_rank
        or (config.checkpoint.load and (not config.checkpoint.load_optim or not config.checkpoint.load_rng))
    ):
        raise ValueError("Qwen4 dialogue requires synchronous torch DCP with optimizer and per-rank RNG state")
    cpu_owners = settings.train.optimizer_cpu_offload
    if cpu_owners and not config.checkpoint.strict_fsdp_dtensor_load:
        raise ValueError("Rank-local CPU AdamW shards require strict native FSDP checkpoint loading")
    host_engram = settings.train.host_engram
    if host_engram and ((config.checkpoint.save and not config.checkpoint.save_optim)
                        or (config.checkpoint.load and not config.checkpoint.load_optim)):
        raise ValueError("FSDP Host Engram checkpoints require the FP32 CPU optimizer state")
    cpu_optimizer = (_fsdp_cpu_adamw(
        config.checkpoint, dense=settings.model.is_dense,
        bucket_bytes=settings.train.cpu_optimizer_bucket_bytes,
        pageable_master=settings.train.cpu_optimizer_pageable_master,
        overlap_transfers=settings.train.cpu_optimizer_overlap_transfers,
        diagnostic_output=None if diagnostic is None else diagnostic.output,
    ) if cpu_owners else nullcontext())
    owned_engram = (
        _trainable_engram_sharding() if cpu_owners and not (settings.model.is_dense or host_engram) else nullcontext()
    )
    token_normalization = _torch_fsdp2_token_normalization() if settings.parallel.torch_fsdp2 else nullcontext()
    loss_validation = None
    if settings.train.defer_masked_loss_validation:
        from .loss_validation import MaskedLossValidation

        loss_validation = MaskedLossValidation()
    with ExitStack() as stack:
        if diagnostic is not None:
            import megatron.training.training as native_training
            from . import callbacks as callbacks_module
            from .flash_next.memory_diagnostic import forbid_checkpoint_publication

            stack.enter_context(forbid_checkpoint_publication(native_training, dcp, callbacks_module))
        if config.checkpoint.load:
            stack.enter_context(patch.object(dcp, "load", partial(_load_fsdp_metadata, dcp.load)))
            if config.checkpoint.ckpt_format == "torch_dcp":
                stack.enter_context(patch.object(dcp, "load_state_dict",
                                                 partial(_load_torch_fsdp2_state, dcp.load_state_dict)))
                if (settings.parallel.torch_fsdp2 and settings.model.is_dense
                        and settings.data.dialogue is not None and config.checkpoint.load_optim):
                    stack.enter_context(_dense_dialogue_adam_resume())
        if qwen4_dialogue_checkpoint:
            from .fsdp2_moe_checkpoint import qwen4_fsdp2_checkpoint

            stack.enter_context(qwen4_fsdp2_checkpoint())
        stack.enter_context(cpu_optimizer)
        if settings.train.torch_fsdp2_bf16_adam_moments or settings.train.torch_fsdp2_adam_master_remainders:
            stack.enter_context(_torch_fsdp2_adam_storage(
                bf16_moments=settings.train.torch_fsdp2_bf16_adam_moments,
                master_remainders=settings.train.torch_fsdp2_adam_master_remainders,
            ))
        stack.enter_context(owned_engram)
        if torch_fsdp2_qwen4:
            if settings.model.is_qwen4 and settings.data.dialogue is not None and settings.train.fp8 is None:
                from .moe_dispatch_lifetime import release_dispatch_maps

                stack.enter_context(release_dispatch_maps())
            stack.enter_context(_torch_fsdp2_expert_meshes(
                hybrid_shard=settings.train.torch_fsdp2_hybrid_shard,
                dense_shard_size=settings.train.torch_fsdp2_dense_shard_size,
                retain_dense_layers=settings.train.torch_fsdp2_retain_dense_layers,
                retain_expert_layers=settings.train.torch_fsdp2_retain_expert_layers,
                accumulate_expert_gradients=settings.train.torch_fsdp2_accumulate_expert_gradients,
                forward_prefetch=settings.train.torch_fsdp2_forward_prefetch,
                expert_prefetch=settings.model.is_qwen4 and settings.train.torch_fsdp2_expert_prefetch,
            ))
            stack.enter_context(_torch_fsdp2_global_shard_norm())
        elif settings.train.torch_fsdp2_dense_shard_size is not None:
            stack.enter_context(_torch_fsdp2_dense_hsdp(settings.train.torch_fsdp2_dense_shard_size))
            stack.enter_context(_torch_fsdp2_global_shard_norm())
        elif settings.parallel.torch_fsdp2 and (
            settings.train.torch_fsdp2_forward_prefetch or settings.train.torch_fsdp2_accumulate_dense_layers
            or settings.train.torch_fsdp2_accumulate_vision_layers or settings.train.torch_fsdp2_vision_stack
            or settings.train.torch_fsdp2_accumulate_output_layer or settings.train.defer_output_backward_prefetch
            or settings.train.skip_masked_head_backward_unshard or settings.train.dp_vocabulary_head
            or settings.train.torch_fsdp2_copy_engine_all_gather or settings.train.torch_fsdp2_decoder_slab_all_gather
            or settings.train.torch_fsdp2_single_weight_all_gather
        ):
            stack.enter_context(_torch_fsdp2_dense_schedule(
                forward_prefetch=settings.train.torch_fsdp2_forward_prefetch,
                accumulate_layers=settings.train.torch_fsdp2_accumulate_dense_layers,
                accumulate_output=settings.train.torch_fsdp2_accumulate_output_layer,
                accumulate_vision=settings.train.torch_fsdp2_accumulate_vision_layers,
                vision_stack=settings.train.torch_fsdp2_vision_stack,
                defer_output_prefetch=settings.train.defer_output_backward_prefetch,
                skip_masked_head_backward_unshard=settings.train.skip_masked_head_backward_unshard,
                dp_vocabulary_head=settings.train.dp_vocabulary_head,
                copy_engine_all_gather=settings.train.torch_fsdp2_copy_engine_all_gather,
                decoder_slab=settings.train.torch_fsdp2_decoder_slab_all_gather,
                single_weight_all_gather=settings.train.torch_fsdp2_single_weight_all_gather,
            ))
        if settings.model.ple_embedding_sharding == "world":
            if settings.model.is_flash_next:
                from .flash_next.host_init import world_engram_cpu_initialization

                # Megatron initializes WORLD inside pretrain(), before model construction.
                stack.enter_context(world_engram_cpu_initialization(defer_distributed_init=True))
            else:
                from .ep_ngram import world_engram_rows

                stack.enter_context(world_engram_rows())
        stack.enter_context(token_normalization)
        if settings.train.loss_weighting == "sqrt":
            from .sqrt_loss import sqrt_gradient_normalization

            stack.enter_context(sqrt_gradient_normalization(config.model.transformer))
        pretrain(config, provider, ModelType.encoder_or_decoder, forward_step, callbacks=callbacks,
                 tensor_metric_observer=loss_validation)


@contextmanager
def _torch_fsdp2_adam_storage(*, bf16_moments, master_remainders):
    from megatron.core import optimizer
    from transformer_engine.pytorch.optimizers import FusedAdam

    if optimizer.Adam is not FusedAdam:
        raise RuntimeError("FSDP2 Adam storage options require Transformer Engine FusedAdam")

    class ShardedFusedAdam(FusedAdam):
        def __init__(self, *args, **kwargs):
            if master_remainders:
                kwargs.update(master_weights=True, store_param_remainders=True, master_weight_dtype=torch.float32,
                              use_decoupled_grad=True)
            if bf16_moments:
                kwargs.update(exp_avg_dtype=torch.bfloat16, exp_avg_sq_dtype=torch.bfloat16)
            super().__init__(*args, **kwargs)

        def initialize_state(self, param, store_param_remainders=None):
            # The Megatron checkpoint template calls initialize_state(p); TE's
            # ordinary lazy step supplies the second argument explicitly.
            if store_param_remainders is None:
                store_param_remainders = self.store_param_remainders and param.dtype == torch.bfloat16
            super().initialize_state(param, store_param_remainders)

    class FP32ShardGradOptimizer(optimizer.FP32Optimizer):
        """Pass FP32 gradient shards to clipping and the fused update."""

        @torch.no_grad()
        def prepare_grads(self):
            for param in self.get_parameters():
                grad = getattr(param, "main_grad", param.grad)
                param.decoupled_grad = None if grad is None else grad.float()
                param.grad = None
            return False

        @torch.no_grad()
        def step_with_ready_grads(self):
            try:
                return super().step_with_ready_grads()
            finally:
                for param in self.get_parameters():
                    param.decoupled_grad = None

    def wrap_shards(adam, config, grad_scaler, init_state_fn):
        if grad_scaler is not None or not config.bf16 or config.use_distributed_optimizer:
            raise ValueError("Adam master remainders require ordinary BF16 FSDP2 optimizer shards")
        # Native clipping reads decoupled_grad in this mode. FSDP2 still
        # owns the sharding, and Megatron's optimizer factory is unchanged.
        local_config = copy(config)
        local_config.use_precision_aware_optimizer = True
        return FP32ShardGradOptimizer(adam, local_config, init_state_fn)

    with ExitStack() as stack:
        stack.enter_context(patch.object(optimizer, "Adam", ShardedFusedAdam))
        if master_remainders:
            stack.enter_context(patch.object(optimizer, "Float16OptimizerWithFloat16Params", wrap_shards))
        yield


def configure_torch_fsdp2_units(models, *, vision_units=True):
    """Shard each hybrid and vision layer independently of the root VL module."""
    model, = models
    language_layers = model.language_model.decoder.layers
    vision_layers = model.vision_model.decoder.layers
    vision_types = {type(layer) for layer in vision_layers} if vision_units else set()
    model._fsdp_modules = {
        *(type(layer) for layer in language_layers),
        *vision_types,
        type(model.vision_model.merger),
        type(model.language_model.output_layer),
    }
    return models


def configure_qwen4_torch_fsdp2_config(config):
    from megatron.training.config import PretrainConfigContainer

    class Qwen4TorchFSDP2Config(PretrainConfigContainer):
        def _validate_ddp_config(self):
            # Check the pinned native requirements on a copy. Qwen4 supplies
            # the expert meshes absent from the native single-mesh wrapper.
            transformer = copy(self.model.transformer)
            transformer.expert_model_parallel_size = 1
            dense_view = replace(self, model=replace(self.model, transformer=transformer))
            PretrainConfigContainer._validate_ddp_config(dense_view)

    return Qwen4TorchFSDP2Config(**{
        field.name: getattr(config, field.name) for field in fields(config) if field.init
    })


def _torch_fsdp2_node_groups(parallel_state):
    dist = torch.distributed
    ranks = dist.get_process_group_ranks(parallel_state.get_data_parallel_group(with_context_parallel=True))
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
    if local_size < 2 or len(ranks) <= local_size or len(ranks) % local_size:
        raise ValueError("Hybrid FSDP2 requires multiple complete nodes in ordinary DP")
    grid = [ranks[offset:offset + local_size] for offset in range(0, len(ranks), local_size)]
    node, slot = divmod(ranks.index(dist.get_rank()), local_size)
    inner = parallel_state.get_expert_model_parallel_group()
    outer = parallel_state.get_expert_data_parallel_group()
    if dist.get_process_group_ranks(inner) != grid[node] or dist.get_process_group_ranks(outer) != [
        row[slot] for row in grid
    ]:
        raise ValueError("Hybrid FSDP2 requires node-local EP and matching cross-node expert DP groups")
    return outer, inner, grid


def _torch_fsdp2_node_mesh(parallel_state):
    outer, inner, grid = _torch_fsdp2_node_groups(parallel_state)
    return DeviceMesh.from_group([outer, inner], "cuda", grid, mesh_dim_names=("replicate", "shard"))


def _dense_hsdp_mesh_shape(placements, shard_size):
    """Check that rank-ordered shards contain whole, contiguous torchrun nodes."""
    world = len(placements)
    local_size = placements[0][2]
    if (not local_size.isdecimal() or int(local_size) < 1 or world % shard_size
            or shard_size % int(local_size) or any(r[2] != local_size for r in placements)):
        raise ValueError("Dense HSDP requires equal torchrun node sizes dividing the shard size and WORLD")
    local_size = int(local_size)
    hosts = set()
    for offset in range(0, world, local_size):
        node = placements[offset:offset + local_size]
        hostname = node[0][0]
        if hostname in hosts or any(row[:2] != (hostname, str(index)) for index, row in enumerate(node)):
            raise ValueError("Dense HSDP requires contiguous nodes in global-rank order and unique node hostnames")
        hosts.add(hostname)
    return world // shard_size, shard_size


def _dense_hsdp_initializer(native, shard_size, *, device_type="cuda"):
    """Share a rank-ordered ordinary-parameter mesh across native wrapper instances."""
    from megatron.core import parallel_state
    from torch.distributed.device_mesh import init_device_mesh

    init = native.TorchFullyShardedDataParallel.__init__
    mesh = None

    def init_with_dense_mesh(wrapper, config, ddp_config, module, *args, **kwargs):
        nonlocal mesh
        dist = torch.distributed
        call = signature(init).bind(wrapper, config, ddp_config, module, *args, **kwargs)
        group = call.arguments.get("process_group")
        if group is None:
            group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        if dist.get_process_group_ranks(group) != list(range(dist.get_world_size())):
            raise RuntimeError("Dense HSDP requires ordinary DP to cover WORLD")
        if mesh is None:
            placements = [None] * dist.get_world_size()
            rank_placement = (socket.gethostname(), os.environ.get("LOCAL_RANK", ""),
                              os.environ.get("LOCAL_WORLD_SIZE", ""))
            dist.all_gather_object(placements, rank_placement)
            shape = _dense_hsdp_mesh_shape(placements, shard_size)
            mesh = init_device_mesh(device_type, shape, mesh_dim_names=("replicate", "shard"))
        # Keep native module selection, parameter attributes and prefetch ordering.
        # The wrapper and its fully_shard() calls must see the same two-dimensional mesh.
        with patch.object(native, "DeviceMesh", SimpleNamespace(from_group=lambda *_: mesh)):
            init(*call.args, **call.kwargs)

    return init_with_dense_mesh


@contextmanager
def _torch_fsdp2_dense_hsdp(shard_size, *, device_type="cuda"):
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native

    init = _dense_hsdp_initializer(native, shard_size, device_type=device_type)

    def init_with_dense_mesh(wrapper, config, ddp_config, module, *args, **kwargs):
        init(wrapper, config, ddp_config, module, *args, **kwargs)
        _torch_fsdp2_delay_global_reduce(module)

    with patch.object(native.TorchFullyShardedDataParallel, "__init__", init_with_dense_mesh):
        yield


def _torch_fsdp2_delay_global_reduce(module, *, hybrid_shard=True, resident_units=()):
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    microbatch = 0

    @torch.compiler.disable
    def set_sync(model, _args):
        nonlocal microbatch
        if model.training and torch.is_grad_enabled():
            microbatch = (microbatch + 1) % get_num_microbatches()
            final = microbatch == 0
            if hybrid_shard:
                model.set_requires_all_reduce(final)
            for unit in resident_units:
                unit.set_requires_gradient_sync(final, recurse=False)
                unit.set_reshard_after_backward(final, recurse=False)

    module.register_forward_pre_hook(set_sync)


def _torch_fsdp2_prefetch_decoder(layers):
    for layer, next_layer in zip(layers[:-1], layers[1:], strict=True):
        layer.set_modules_to_forward_prefetch([next_layer])


def _torch_fsdp2_prefetch_qwen4_experts(decoder):
    """Keep at most one decoder layer's dense and expert gathers ahead of use."""
    config = decoder.config
    starts = {0}
    if config.recompute_granularity == "full":
        size = config.recompute_num_layers
        if config.recompute_method == "uniform" and size > 0:
            starts = range(0, len(decoder.layers), size)
        elif config.recompute_method == "block" and size >= 0:
            # The first N blocks replay individually. The rest run together.
            starts = range(size + 1)
        else:
            raise ValueError("Unsupported Qwen4 decoder recomputation schedule for expert prefetch")

    # FSDP2 issues these gathers after the source's copy-out, before compute.
    # Never prefetch across replay boundaries: during backward the next group
    # has already run, so no consumer would wait on that prefetched result.
    for index, layer in enumerate(decoder.layers):
        experts = layer.mlp.experts
        if index in starts:
            layer.set_modules_to_forward_prefetch([experts])
        else:
            # Dense and expert meshes share an all-gather stream. Queue in
            # consumption order so the dense layer needn't wait on its experts.
            decoder.layers[index - 1].mlp.experts.set_modules_to_forward_prefetch([layer, experts])


def _init_with_vision_stack(init, wrapper, config, ddp_config, module, decoder, *args, **kwargs):
    """Use native wrapping/prefetch order, replacing only the visual decoder subtree."""
    from megatron.core import tensor_parallel
    from torch.distributed.fsdp import FSDPModule

    call = signature(init).bind(wrapper, config, ddp_config, module, *args, **kwargs)
    call.apply_defaults()
    # Core adds the class selectors of *all* modules to its defaults before wrapping.
    # Evaluate that same selection once. TransformerLayer can match both towers, so
    # dropping a class globally would also change the language model's sharding.
    native_types = set(call.arguments["sub_modules_to_wrap"])
    if config.transformer_impl == "local":
        native_types.discard(tensor_parallel.ColumnParallelLinear)
    modules = tuple(module.modules())
    inside_decoder = {id(child) for child in decoder.modules()}
    with ExitStack() as stack:
        for child in modules:
            extra_types = getattr(child, "_fsdp_modules", ())
            if extra_types:
                native_types.update(extra_types)
                stack.enter_context(patch.object(child, "_fsdp_modules", ()))
        types = tuple(native_types)
        owners = {id(child) for child in modules if id(child) not in inside_decoder and isinstance(child, types)}
        owners.add(id(decoder))

        class SelectedUnits:
            # The pinned native wrapper tests each selector with isinstance().
            def __instancecheck__(self, candidate):
                return id(candidate) in owners

        call.arguments["sub_modules_to_wrap"] = {SelectedUnits()}
        init(*call.args, **call.kwargs)

    if not isinstance(decoder, FSDPModule) or any(
        isinstance(child, FSDPModule) for child in decoder.modules() if child is not decoder
    ):
        raise RuntimeError("Expected a single FSDP2 owner for the complete Qwen3.5 vision decoder")


def _preserve_native_logits_backward(head, _args, kwargs):
    if torch.is_grad_enabled() and (kwargs.get("ce_labels") is None or kwargs.get("ce_mask") is None):
        # Ordinary logits need the weight for dX. An arbitrary caller can keep
        # that graph alive across later forwards, so leave native unsharding
        # enabled for this wrapper after such a call. no_grad inference is safe.
        head.set_unshard_in_backward(True)


def _exclude_dp_vocabulary_head_from_prefetch(model):
    from torch.distributed.fsdp import FSDPModule

    head = model.language_model.output_layer
    parameters = tuple(head.parameters())
    if not isinstance(head, FSDPModule) or len(parameters) != 1 or parameters[0] is not head.weight:
        raise RuntimeError("DP vocabulary head requires a separate native FSDP2 owner for its weight")
    # The labeled path bypasses the head's native forward and backward hooks.
    # Keep any later unit's backward prefetch aimed at the preceding unit.
    head_state = head._get_fsdp_state()
    for module in model.modules():
        if isinstance(module, FSDPModule):
            state = module._get_fsdp_state()
            if head_state in state._states_to_forward_prefetch:
                state._states_to_forward_prefetch.remove(head_state)
            if head_state in state._states_to_backward_prefetch:
                targets = (
                    target for item in state._states_to_backward_prefetch
                    for target in (head_state._states_to_backward_prefetch if item is head_state else [item])
                )
                state._states_to_backward_prefetch = list(dict.fromkeys(targets))


@contextmanager
def _torch_fsdp2_dense_schedule(
    *, forward_prefetch, accumulate_layers, accumulate_vision, accumulate_output=False,
    defer_output_prefetch=False, vision_stack=False, skip_masked_head_backward_unshard=False,
    copy_engine_all_gather=False, single_weight_all_gather=False, dp_vocabulary_head=False,
    decoder_slab=False,
):
    """Configure decoder prefetch and per-optimizer-step residency on selected FSDP units."""
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from megatron.core.utils import unwrap_model

    init = native.TorchFullyShardedDataParallel.__init__
    slab_installed = False

    def init_with_schedule(wrapper, config, ddp_config, module, *args, **kwargs):
        nonlocal slab_installed
        if decoder_slab and slab_installed:
            raise RuntimeError("Decoder slab all-gather permits one native FSDP2 model wrapper")
        if vision_stack:
            decoder = unwrap_model(module).vision_model.decoder
            _init_with_vision_stack(init, wrapper, config, ddp_config, module, decoder, *args, **kwargs)
        else:
            init(wrapper, config, ddp_config, module, *args, **kwargs)
        model = unwrap_model(module)
        if copy_engine_all_gather:
            from .copy_engine import install_copy_engine_all_gather

            install_copy_engine_all_gather(model, wrapper.process_group)
        if single_weight_all_gather:
            from .fsdp_single_all_gather import single_parameter_all_gather

            language = model.language_model
            if language.share_embeddings_and_output_weights:
                raise ValueError("Direct single-weight all-gather requires untied language weights")
            schedule.enter_context(single_parameter_all_gather((language.embedding, language.output_layer)))
        layers = list(model.language_model.decoder.layers)
        if skip_masked_head_backward_unshard:
            from torch.distributed.fsdp import FSDPModule

            language = model.language_model
            head = language.output_layer
            if (not isinstance(head, FSDPModule) or language.share_embeddings_and_output_weights
                    or not getattr(head.forward, "_action58_masked_head", False)):
                raise ValueError("Backward unshard suppression requires the separately wrapped untied Action58 masked head")
            head.set_unshard_in_backward(False)
            head.register_forward_pre_hook(_preserve_native_logits_backward, with_kwargs=True)
        if defer_output_prefetch:
            head = model.language_model.output_layer
            # Megatron orders explicit prefetch by registered FSDP units. Fail
            # closed if its schedule or the model hierarchy changes.
            if head._get_fsdp_state()._states_to_backward_prefetch != [layers[-1]._get_fsdp_state()]:
                raise RuntimeError("Expected output_layer backward prefetch target to be the final decoder unit")
            # In pinned torch, [] enables implicit reverse-order prefetch. The
            # head finishes its own unshard before explicit prefetch runs, so
            # this public API self-target is already resident and issues no AG.
            head.set_modules_to_backward_prefetch([head])
        if accumulate_layers > len(layers):
            raise ValueError(f"Requested {accumulate_layers} resident sublayers but decoder has {len(layers)}")
        resident = layers[-accumulate_layers:] if accumulate_layers else []
        if accumulate_output:
            from torch.distributed.fsdp import FSDPModule

            head = model.language_model.output_layer
            if model.language_model.share_embeddings_and_output_weights or not isinstance(head, FSDPModule):
                raise ValueError("Output layer accumulation requires an untied, separately wrapped FSDP2 head")
            resident.append(head)
        if accumulate_vision:
            resident.extend([model.vision_model.decoder] if vision_stack else model.vision_model.decoder.layers)
        if resident:
            for layer in resident:
                layer.set_reshard_after_forward(False, recurse=False)
            _torch_fsdp2_delay_global_reduce(module, hybrid_shard=False, resident_units=resident)
        if forward_prefetch:
            _torch_fsdp2_prefetch_decoder(layers)
        if dp_vocabulary_head:
            _exclude_dp_vocabulary_head_from_prefetch(model)
        if decoder_slab:
            from .decoder_slab_all_gather import decoder_slab_all_gather

            schedule.enter_context(decoder_slab_all_gather(layers, wrapper.process_group))
            slab_installed = True

    with ExitStack() as schedule:
        schedule.enter_context(patch.object(native.TorchFullyShardedDataParallel, "__init__", init_with_schedule))
        yield


@contextmanager
def _torch_fsdp2_expert_meshes(
    *, hybrid_shard, retain_expert_layers, retain_dense_layers=0,
    accumulate_expert_gradients=False, forward_prefetch=False, expert_prefetch=False, dense_shard_size=None,
):
    if dense_shard_size is not None and (not hybrid_shard or dense_shard_size not in (16, 32)):
        raise ValueError("Qwen4 cross-node dense sharding requires HSDP with shard size 16 or 32")
    if forward_prefetch and expert_prefetch:
        raise ValueError("Qwen4 expert and dense forward prefetch schedules are mutually exclusive")
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.core import parallel_state
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.utils import unwrap_model

    init = native.TorchFullyShardedDataParallel.__init__
    if dense_shard_size is not None:
        init = _dense_hsdp_initializer(native, dense_shard_size)

    def shard_owner(module, mesh, *, reshard):
        attributes = {name: dict(vars(param)) for name, param in module.named_parameters()}
        native.fully_shard(module, mesh=mesh, reshard_after_forward=reshard)
        for name, param in module.named_parameters():
            for attribute, value in attributes[name].items():
                setattr(param, attribute, value)

    def init_with_expert_meshes(wrapper, config, ddp_config, module, *args, **kwargs):
        if dense_shard_size is not None:
            # Only the ordinary mesh spans more than one node per shard.
            # Expert lanes still have to match the original node-local EP grid.
            _torch_fsdp2_node_groups(parallel_state)
        expert_mesh = DeviceMesh.from_group(parallel_state.get_expert_data_parallel_group(), "cuda")
        engram_mesh = DeviceMesh.from_group(parallel_state.get_tensor_model_parallel_group(), "cuda")
        retained = set()
        if retain_expert_layers or retain_dense_layers or forward_prefetch:
            layers = unwrap_model(module).language_model.decoder.layers
        if retain_expert_layers:
            retained = {layer.mlp.experts for layer in layers[-retain_expert_layers:]}
        # Wrap these children before dense parent layers so FSDP does not
        # gather the weights of different EP or Engram owners together.
        for child in tuple(module.modules()):
            if isinstance(child, TEGroupedMLP):
                shard_owner(child, expert_mesh, reshard=child not in retained)
            elif isinstance(child, FrozenEPNgramEmbedding):
                shard_owner(child, engram_mesh, reshard=False)
        if hybrid_shard and dense_shard_size is None:
            dense_mesh = _torch_fsdp2_node_mesh(parallel_state)
            fully_shard = native.fully_shard

            def shard_dense(child, **shard_kwargs):
                return fully_shard(child, **{**shard_kwargs, "mesh": dense_mesh})

            with patch.object(native, "fully_shard", shard_dense):
                init(wrapper, config, ddp_config, module, *args, **kwargs)
        else:
            init(wrapper, config, ddp_config, module, *args, **kwargs)
        # Keep the dense parent resident independently of its nested expert mesh.
        dense = tuple(layers[-retain_dense_layers:]) if retain_dense_layers else ()
        for layer in dense:
            layer.set_reshard_after_forward(False, recurse=False)
        if forward_prefetch:
            _torch_fsdp2_prefetch_decoder(layers)
        if expert_prefetch:
            _torch_fsdp2_prefetch_qwen4_experts(unwrap_model(module).language_model.decoder)
        if hybrid_shard or accumulate_expert_gradients:
            _torch_fsdp2_delay_global_reduce(
                module, hybrid_shard=hybrid_shard,
                resident_units=dense + (tuple(retained) if accumulate_expert_gradients else ()),
            )

    with patch.object(native.TorchFullyShardedDataParallel, "__init__", init_with_expert_meshes):
        yield


def _torch_fsdp2_token_normalization():
    from megatron.core.distributed import TorchFullyShardedDataParallel

    @torch.no_grad()
    def scale_gradients(wrapper, scaling_factor):
        # PyTorch's FSDP2 reduces by the DP mean. Megatron computes a
        # global answer-token denominator and expects summed gradients.
        gradients_by_size = {}
        for param in wrapper.parameters():
            grad = param.grad
            if grad is not None:
                gradients_by_size.setdefault(grad.device_mesh.size(), []).append(grad.to_local())
        for mesh_size, local_gradients in gradients_by_size.items():
            torch._foreach_mul_(local_gradients, scaling_factor * mesh_size)

    return patch.object(TorchFullyShardedDataParallel, "scale_gradients", scale_gradients)


def _torch_fsdp2_global_shard_norm():
    from megatron.core.optimizer import optimizer

    native_norm = optimizer.get_grad_norm_fp32

    def norm(grads_for_norm, norm_type=2, grad_stats_parallel_group=None):
        # Dense DP, expert DP and singleton Engram meshes together partition
        # the model. Each gradient element contributes once across WORLD.
        if isinstance(grads_for_norm, torch.Tensor):
            grads_for_norm = [grads_for_norm]
        local_grads = []
        for grad in grads_for_norm:
            if isinstance(grad, DTensor):
                coordinates = grad.device_mesh.get_coordinate()
                if any(placement.is_replicate() and coordinate != 0 for placement, coordinate in zip(
                    grad.placements, coordinates, strict=True
                )):
                    continue
                grad = grad.to_local()
            local_grads.append(grad)
        return native_norm(local_grads, norm_type, grad_stats_parallel_group=torch.distributed.group.WORLD)

    return patch.object(optimizer, "get_grad_norm_fp32", norm)


def _fsdp_cpu_adamw(checkpoint, *, dense, bucket_bytes=None, pageable_master=False,
                    overlap_transfers=False, diagnostic_output=None):
    from megatron.core import optimizer

    from .fsdp_optimizer import (
        CPU_ADAMW_OWNER_KEY,
        QWEN4_CPU_ADAMW_OWNER_KEY,
        make_cpu_fsdp_optimizer,
    )

    owner_key = CPU_ADAMW_OWNER_KEY if dense else QWEN4_CPU_ADAMW_OWNER_KEY
    load_owner_key = owner_key
    if dense and checkpoint.load:
        from megatron.training.checkpointing import get_load_checkpoint_path

        path = get_load_checkpoint_path(checkpoint.load, checkpoint)
        state_keys = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
        current = f"optimizer.{owner_key}."
        legacy = f"optimizer.{QWEN4_CPU_ADAMW_OWNER_KEY}."
        if not any(key.startswith(current) for key in state_keys) and any(key.startswith(legacy) for key in state_keys):
            load_owner_key = QWEN4_CPU_ADAMW_OWNER_KEY
    if type(overlap_transfers) is not bool:
        raise ValueError('CPU optimizer overlap must be boolean')
    if overlap_transfers and (diagnostic_output is None or bucket_bytes is None or pageable_master):
        raise ValueError('CPU optimizer overlap requires a bounded pinned local diagnostic')
    kwargs = {}
    if bucket_bytes is not None:
        from .flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
        from .flash_next.optimizer_progress import optimizer_progress_writer

        progress = optimizer_progress_writer(checkpoint.save, diagnostic_output=diagnostic_output)
        kwargs = {'optimizer_factory': partial(BucketedCPUShardAdamW, bucket_bytes=bucket_bytes,
                                              pageable_master=pageable_master, progress=progress,
                                              overlap_transfers=overlap_transfers,
                                              synchronize_preflight=True),
                  'enforce_global_finite': True}
    adapter = make_cpu_fsdp_optimizer(
        optimizer.FullyShardedOptimizer, owner_key=owner_key, load_owner_key=load_owner_key, **kwargs,
    )
    return patch.object(optimizer, "FullyShardedOptimizer", adapter)


@contextmanager
def _trainable_engram_sharding():
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.core.distributed.fsdp import mcore_adapter_v2

    collect = mcore_adapter_v2.FsdpUnitCollector.collect
    fully_shard = mcore_adapter_v2.fully_shard

    def collect_with_engram(collector, model):
        units = collect(collector, model)
        engram, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
        if not engram.weight.requires_grad or engram in units or engram.expt_dp_group.size() != 1:
            raise ValueError("Trainable FSDP Engram requires one independent EP owner per shard")
        # Register the child before the native collector's containing transformer.
        # Its parameters must never join that transformer's ordinary-DP FSDP unit.
        return [engram, *units]

    def shard_with_engram_placement(module, **kwargs):
        if isinstance(module, FrozenEPNgramEmbedding):
            mesh = DeviceMesh.from_group(module.expt_dp_group, "cuda", mesh_dim_names=("expert_dp",))
            placement = mcore_adapter_v2._DATA_PARALLEL_PLACEMENTS["optim_grads_params"]
            kwargs.update(
                mesh=mesh,
                placements=mcore_adapter_v2.Placements(
                    dp_axes=[0], parameter=[placement.parameter], gradient=[placement.gradient],
                    optimizer=[placement.optimizer],
                ),
                grad_scale=1.0,
            )
        return fully_shard(module, **kwargs)

    with (
        patch.object(mcore_adapter_v2.FsdpUnitCollector, "collect", collect_with_engram),
        patch.object(mcore_adapter_v2, "fully_shard", shard_with_engram_placement),
    ):
        yield


def _ple_checkpoint_view(module, state, prefix, _metadata):
    # Each EP rank owns different rows. DCP needs the global layout to save them all.
    key = prefix + "weight"
    value = state[key]
    local = value.to_local() if isinstance(value, DTensor) else value
    if local.shape != (module.local_num_embeddings, module.embedding_dim):
        raise ValueError("Engram checkpoint must expose the complete rows of its EP owner")
    state[key] = DTensor.from_local(local, module.ple_checkpoint_mesh, (Shard(0),), run_check=False)


def _ple_restore_local_rows(module, state, prefix, *_):
    key = prefix + "weight"
    if key in state and isinstance(state[key], DTensor):
        local_rows = state[key].to_local()
        if isinstance(module.weight, DTensor):
            # Native FSDP registered its optimizer view on the owner-local mesh.
            # Convert the checkpoint's full EP mesh view back to that exact storage.
            current = module.weight.detach()
            with torch.no_grad():
                current.to_local().copy_(local_rows)
            state[key] = current
        else:
            state[key] = local_rows


@torch.no_grad()
def load_unwrapped_init_checkpoint(models, init):
    """Strictly load a torch_dist init into the materialized, unwrapped model."""
    from megatron.bridge.conversion.checkpoint import resolve_checkpoint_path
    from megatron.core import dist_checkpointing, parallel_state

    model, = models
    if init is not None:
        checkpoint = str(resolve_checkpoint_path(init))
        common = dist_checkpointing.load_common_state_dict(checkpoint)
        metadata = dict(dist_checkpointing.load_content_metadata(preloaded_state_dict=common) or {})
        metadata["dp_cp_group"] = parallel_state.get_data_parallel_group(with_context_parallel=True)
        template = {"model": model.sharded_state_dict(metadata=metadata)}
        loaded = dist_checkpointing.load(template, checkpoint)
        model.load_state_dict(loaded["model"], strict=True)
        if torch.distributed.get_rank() == 0:
            print(f"Loaded Bridge weights into the unwrapped model from {checkpoint}", flush=True)
    return models


@torch.no_grad()
def prepare_fsdp_model(models, *, init, has_engram=True, trainable_engram=False, host_engram=False,
                       frozen_host_engram=False):
    """Load torch_dist weights before wrapping and register any EP-owned rows."""
    model, = models
    load_unwrapped_init_checkpoint(models, init)

    if not has_engram:
        return models

    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    embedding, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
    local_shape = (embedding.local_num_embeddings, embedding.embedding_dim)
    if embedding.weight.requires_grad != trainable_engram or embedding.weight.shape != local_shape:
        raise ValueError("Qwen4 EP row shard layout differs from its Megatron-FSDP training mode")
    if frozen_host_engram and (host_engram or trainable_engram):
        raise ValueError('frozen host Engram cannot use trainable host ownership')
    if frozen_host_engram:
        from .host_engram import enable_frozen_host_engram

        enable_frozen_host_engram(models)
    elif host_engram:
        from .host_engram import enable_host_engram

        # DCP restores the FP32 optimizer storage in place before model load.
        enable_host_engram(models, restore_master_from_model=False)
    elif not trainable_engram:
        # Keep the historical frozen rows outside native FSDP parameter ownership.
        local_weight = embedding.weight.detach()
        del embedding.weight
        embedding.register_buffer("weight", local_weight)
    device_type = "cpu" if host_engram or frozen_host_engram else "cuda"
    embedding.ple_checkpoint_mesh = DeviceMesh.from_group(embedding.ep_group, device_type, mesh_dim_names=("ep",))
    embedding.register_state_dict_post_hook(_ple_checkpoint_view)
    embedding.register_load_state_dict_pre_hook(_ple_restore_local_rows)
    return models
