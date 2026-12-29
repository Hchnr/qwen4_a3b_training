"""Serializable Flash-Next builder settings for the guarded training path.

These application-owned targets are deliberately not installed into the
production recipe yet. Trusted entry points must register them before reading
their serialized configuration; the global target allowlist remains enabled.
"""

from copy import deepcopy
from dataclasses import dataclass, fields
from typing import ClassVar

from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import Qwen4ExpVLModelConfig
from megatron.bridge.utils.activation_map import str_to_callable
from megatron.training.config.instantiate_utils import target_allowlist


@dataclass(kw_only=True)
class FlashNextVLModelConfig(Qwen4ExpVLModelConfig):
    """Bridge model config with an explicit, restorable QSA query chunk."""

    qsa_query_chunk: int
    qsa_packed_shortcut: bool = False
    builder: ClassVar[str] = 'qwen_sft.megatron.flash_next.builder.FlashNextVLModelBuilder'

    def __setattr__(self, name, value):
        if name == 'builder' and value != type(self).builder:
            raise ValueError('Flash-Next checkpoint specifies an unexpected builder')
        super().__setattr__(name, value)

    def __post_init__(self, mrope_section, hetereogenous_dist_checkpoint):
        super().__post_init__(mrope_section, hetereogenous_dist_checkpoint)
        # Native ConfigContainer.from_yaml calls instantiate directly, bypassing
        # the Bridge model's from_dict activation-symbol restoration.
        if isinstance(self.transformer.activation_func, str):
            self.transformer.activation_func = str_to_callable(self.transformer.activation_func)
        if not callable(self.transformer.activation_func):
            raise ValueError('Flash-Next transformer activation must resolve to a callable')
        self.validate_query_chunk()

    def validate_query_chunk(self):
        if type(self.qsa_query_chunk) is not int or self.qsa_query_chunk < 1:
            raise ValueError('Flash-Next qsa_query_chunk must be a positive integer')
        if type(self.qsa_packed_shortcut) is not bool:
            raise ValueError('Flash-Next qsa_packed_shortcut must be a boolean')

    def validate(self):
        self.validate_query_chunk()
        super().validate()

    @classmethod
    def from_dict(cls, data):
        expected_target = f'{cls.__module__}.{cls.__qualname__}'
        if data.get('_target_') != expected_target or data.get('_builder_') != cls.builder:
            raise ValueError('Flash-Next checkpoint specifies an unexpected config or builder')
        return super().from_dict(data)


def register_flash_next_config_targets():
    """Trust only these application-owned targets in each fresh process."""
    target_allowlist.add_exact('qwen_sft.megatron.flash_next.model_config.FlashNextVLModelConfig')
    target_allowlist.add_exact('qwen_sft.megatron.flash_next.builder.FlashNextVLModelBuilder')


def flash_next_config_from_hf(base, *, query_chunk, packed_shortcut=False):
    """Copy the pinned HF-derived config without mutating its source object."""
    if type(base) is not Qwen4ExpVLModelConfig:
        raise TypeError('expected the pinned Bridge Qwen4ExpVLModelConfig')
    values = deepcopy({field.name: getattr(base, field.name) for field in fields(base) if field.init})
    return FlashNextVLModelConfig(**values, qsa_query_chunk=query_chunk, qsa_packed_shortcut=packed_shortcut)
