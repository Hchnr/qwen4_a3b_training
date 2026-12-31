"""Expose the shared Action58 loader as a native Megatron dataset provider."""

import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from megatron.training.datasets.base import DATASET_PROVIDERS, CustomDatasetConfig

from qwen_sft.config import RunSettings
from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader


@dataclass
class Action58DatasetConfig(CustomDatasetConfig):
    settings: RunSettings
    # Megatron writes dataset constructor fields to run_config.yaml.
    _runtime: LoaderRuntime = field(default_factory=LoaderRuntime, init=False, repr=False, compare=False)

    allowed_dataloader_types = ("external",)
    required_micro_batch_size = 1
    is_sft = True

    @property
    def sequence_length(self) -> int:
        return self.settings.sft.sequence_length

    def validate(self) -> None:
        self.settings.validate()


def action58_provider(sample_counts, dataset: Action58DatasetConfig, *, native_context):
    if sample_counts[1:] != [0, 0] or native_context.micro_batch_size != 1:
        raise ValueError("Action58 expects training only and MBS=1")
    group = native_context.pg_collection.dp
    if group is None:
        raise RuntimeError("Ordinary model data parallel group is required")
    if dataset.settings.model.text_only:
        from qwen_sft.data.tulu import build_text_loader

        return build_text_loader(dataset.settings, dataset._runtime, group), None, None
    if dataset.settings.data.dialogue is not None:
        from qwen_sft.data.dialogue_training import build_dialogue_loader

        return build_dialogue_loader(dataset.settings, dataset._runtime, group), None, None
    loader = build_action58_loader(dataset.settings, dataset._runtime, dp_group=group)
    if dataset.settings.data.balance_fixed_packs:
        from megatron.core import parallel_state
        from qwen_sft.data.pack_layout import FixedPackLayout

        if (os.environ.get("LOCAL_WORLD_SIZE") != "8" or dist.get_world_size() != 8
                or loader.dp_size != 8 or loader.grad_accumulation != 4):
            raise ValueError("Whole-pack balancing requires DP8 and GA4")
        cpu_group = parallel_state.get_data_parallel_group_gloo()
        if dist.get_process_group_ranks(cpu_group) != dist.get_process_group_ranks(group):
            raise ValueError("Whole-pack balancing requires matching DP CPU and GPU group ranks")
        loader.pack_layout = FixedPackLayout(cpu_group, len(dataset.settings.data.fixed_sources))
    if dataset.settings.model.is_flash_next:
        # Flash-Next stages an entire update before Megatron's first forward so
        # its three loss denominators are known over both GA and ordinary DP.
        from .flash_next.update_batch import UpdateBatchBuffer

        if dataset.settings.parallel.tp != 1:
            raise ValueError("Flash-Next update staging requires TP=1")
        reduction_device = (torch.device("cuda", torch.cuda.current_device())
                            if dist.get_backend(group) == "nccl" else torch.device("cpu"))
        buffer = UpdateBatchBuffer(loader, accumulation=loader.grad_accumulation,
                                   dp_group=group, reduction_device=reduction_device)
        dataset._runtime.update_buffer = buffer
        return buffer, None, None
    if dataset.settings.data.tp_batch_broadcast and dataset.settings.parallel.tp > 1:
        from .batch_broadcast import TensorParallelBatchIterator

        loader = TensorParallelBatchIterator(loader, native_context.pg_collection.tp)
    return loader, None, None


def check_tensor_parallel_batch(runtime: LoaderRuntime, tp_size: int) -> None:
    """Check all TP replicas before their visual and language collectives."""
    loader = runtime.loader
    record = loader.pending[-1]
    fields = ("input_ids_hash", "labels_hash", "mask_hash", "pixels_hash", "grid", "segment_lengths")
    identity = (record.global_id, tuple(sample.key for sample in record.samples or (record,)),
                tuple(record.trace.get(field) for field in fields))
    gathered = [None] * dist.get_world_size()
    # Every rank sees any mismatch before entering the model collectives.
    dist.all_gather_object(gathered, (loader.dp_rank, identity))
    batches: dict[int, list] = {}
    for dp_rank, fingerprint in gathered:
        batches.setdefault(dp_rank, []).append(fingerprint)
    if len(batches) != loader.dp_size or any(
        len(peers) != tp_size or any(peer != peers[0] for peer in peers) for peers in batches.values()
    ):
        raise RuntimeError("Tensor-parallel peers received different Action58 microbatches")


DATASET_PROVIDERS[Action58DatasetConfig] = action58_provider
