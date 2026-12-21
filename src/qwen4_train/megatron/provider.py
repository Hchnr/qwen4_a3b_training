"""Expose the shared Action58 loader as a native Megatron dataset provider."""

from dataclasses import dataclass, field

from megatron.training.datasets.base import DATASET_PROVIDERS, CustomDatasetConfig

from qwen4_train.config import RunSettings
from qwen4_train.data.action58 import LoaderRuntime, build_action58_loader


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
        return self.settings.sft.max_sequence_length

    def validate(self) -> None:
        self.settings.validate()


def action58_provider(sample_counts, dataset: Action58DatasetConfig, *, native_context):
    if sample_counts[1:] != [0, 0] or native_context.micro_batch_size != 1:
        raise ValueError("Action58 expects training only and MBS=1")
    group = native_context.pg_collection.dp
    if group is None:
        raise RuntimeError("Ordinary model data parallel group is required")
    loader = build_action58_loader(dataset.settings, dataset._runtime, dp_group=group)
    return loader, None, None


DATASET_PROVIDERS[Action58DatasetConfig] = action58_provider
