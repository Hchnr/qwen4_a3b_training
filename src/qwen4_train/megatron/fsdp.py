"""Adapt Qwen4's frozen EP embedding and Bridge weights to native Megatron-FSDP."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Shard


def _load_fsdp_metadata(load, state_dict, *args, checkpoint_id=None, **kwargs):
    # The pinned metadata probe still requests legacy args from DCP. Native
    # config runs save their settings in run_config.yaml. Keep all other loads strict.
    if (checkpoint_id is not None and state_dict.keys() == {"args", "iteration", "checkpoint_version"}
            and all(value is None for value in state_dict.values())
            and (Path(checkpoint_id) / "run_config.yaml").is_file()):
        if "args" not in dcp.FileSystemReader(checkpoint_id).read_metadata().state_dict_metadata:
            del state_dict["args"]
    return load(state_dict, *args, checkpoint_id=checkpoint_id, **kwargs)


def pretrain_fsdp(config, forward_step, *, callbacks):
    """Launch native training with the Action58 provider and FSDP checkpoint format."""
    from megatron.core.enums import ModelType
    from megatron.training.datasets import providers
    from megatron.training.datasets.base import get_dataset_provider
    from megatron.training.global_vars import set_run_config
    from megatron.training.training import pretrain

    # The convenience API currently accepts torch_dist only. The native loop
    # supports fsdp_dtensor and accepts the registered external data provider.
    config.validate()
    set_run_config(config)
    provider = partial(
        providers.call_dataset_provider,
        provider=get_dataset_provider(config.data.dataset),
        data_config=config.data,
        built_on_rank=providers.is_dataset_built_on_rank,
    )
    provider.is_distributed = True
    metadata_reader = patch.object(dcp, "load", partial(_load_fsdp_metadata, dcp.load)) if config.checkpoint.load else nullcontext()
    with metadata_reader:
        pretrain(config, provider, ModelType.encoder_or_decoder, forward_step, callbacks=callbacks)


def _ple_checkpoint_view(module, state, prefix, _metadata):
    # Each EP rank owns different rows. DCP needs the global layout to save them all.
    key = prefix + "weight"
    state[key] = DTensor.from_local(state[key], module.ple_checkpoint_mesh, (Shard(0),), run_check=False)


def _ple_restore_local_rows(module, state, prefix, *_):
    key = prefix + "weight"
    if key in state and isinstance(state[key], DTensor):
        state[key] = state[key].to_local()


@torch.no_grad()
def prepare_fsdp_model(models, *, init):
    """Load torch_dist weights before wrapping and keep PLE rows on their owners."""
    from megatron.bridge.conversion.checkpoint import resolve_checkpoint_path
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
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

    embedding, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
    local_shape = (embedding.local_num_embeddings, embedding.embedding_dim)
    if embedding.weight.requires_grad or embedding.weight.shape != local_shape:
        raise ValueError("Expected the frozen Qwen4 EP row shard before Megatron-FSDP wrapping")
    # The table already uses token requests across EP. FSDP's ordinary DP
    # placement would gather fragments of unrelated row shards into one table.
    local_weight = embedding.weight.detach()
    del embedding.weight
    embedding.register_buffer("weight", local_weight)
    embedding.ple_checkpoint_mesh = DeviceMesh.from_group(embedding.ep_group, "cuda", mesh_dim_names=("ep",))
    embedding.register_state_dict_post_hook(_ple_checkpoint_view)
    embedding.register_load_state_dict_pre_hook(_ple_restore_local_rows)
    return models
