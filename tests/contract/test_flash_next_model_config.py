"""Pinned Flash-Next config serialization and fresh-process builder forwarding."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config')
from megatron.bridge import AutoBridge
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.qwen.qwen4_moe.validation.proxy import proxy_config
from megatron.training.config.container import PretrainConfigContainer
from megatron.training.config.instantiate_utils import InstantiationException, instantiate, InstantiationMode
from megatron.training.config.utils import sanitize_dataclass_config
from megatron.training.config.yaml_utils import safe_yaml_representers
from transformers import Qwen4ExpConfig

import qwen_sft.megatron.flash_next.builder as builder_module
from qwen_sft.megatron.flash_next.model_config import (
    FlashNextVLModelConfig, flash_next_config_from_hf, register_flash_next_config_targets,
)

MODEL_CONFIG = Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json')


@pytest.fixture(scope='module')
def base():
    if not MODEL_CONFIG.is_file():
        pytest.skip('pinned Flash-Next HF config is not available')
    config = proxy_config(json.loads(MODEL_CONFIG.read_text()))
    config['text_config']['num_hidden_layers'] = 4
    config['text_config']['layer_types'] = config['text_config']['layer_types'][:4]
    config['text_config']['num_experts_per_tok'] = 10
    return AutoBridge.from_hf_config(Qwen4ExpConfig.from_dict(config)).get_model_config()


def test_base_conversion_and_fresh_process_restore(base, tmp_path, monkeypatch):
    config = flash_next_config_from_hf(base, query_chunk=32)
    assert config.transformer is not base.transformer
    assert config.transformer.mrope_section == base.transformer.mrope_section
    assert config.vision_config == base.vision_config
    assert config.qsa_query_chunk == 32
    assert config.qsa_packed_shortcut is False
    data = config.as_dict()
    assert data['_target_'] == 'qwen_sft.megatron.flash_next.model_config.FlashNextVLModelConfig'
    assert data['_builder_'] == 'qwen_sft.megatron.flash_next.builder.FlashNextVLModelBuilder'
    assert data['qsa_query_chunk'] == 32
    path = tmp_path / 'model.yaml'
    with safe_yaml_representers():
        path.write_text(yaml.safe_dump(data))
    run_path = tmp_path / 'run_config.yaml'
    run = _pretrain_common()
    run.model = config
    run.to_yaml(str(run_path))
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--restore', str(path), str(run_path)],
                   env=env, check=True, timeout=120)
    register_flash_next_config_targets()
    restored = FlashNextVLModelConfig.from_dict(yaml.safe_load(path.read_text()))
    calls = []
    monkeypatch.setattr(builder_module, 'build_flash_next_vl_model', lambda cfg, group, **kw: calls.append((cfg, group, kw)))
    restored.get_builder_cls()(restored).build_model('test-group')
    assert len(calls) == 1 and calls[0][0] is restored
    assert calls[0][1] == 'test-group' and calls[0][2]['query_chunk'] == 32


@pytest.mark.parametrize('bad', [0, -1, True, 1.5, '32', None])
def test_invalid_query_chunk_is_rejected(base, bad):
    with pytest.raises(ValueError, match='positive integer'):
        flash_next_config_from_hf(base, query_chunk=bad)


def test_corrupt_or_missing_checkpoint_fields_fail_closed(base):
    register_flash_next_config_targets()
    cfg = flash_next_config_from_hf(base, query_chunk=32)
    data = cfg.as_dict()
    for bad in (0, -2, True, None):
        with pytest.raises(ValueError, match='positive integer'):
            FlashNextVLModelConfig.from_dict({**data, 'qsa_query_chunk': bad})
    with pytest.raises(TypeError, match='qsa_query_chunk'):
        FlashNextVLModelConfig.from_dict({key: value for key, value in data.items()
                                        if key != 'qsa_query_chunk'})
    for changed in ({'_builder_': base.builder}, {'_target_': base.as_dict()['_target_']}):
        with pytest.raises(ValueError, match='unexpected config or builder'):
            FlashNextVLModelConfig.from_dict({**data, **changed})
    with pytest.raises(ValueError, match='Unknown activation function'):
        FlashNextVLModelConfig.from_dict(
            {**data, 'transformer': {**data['transformer'], 'activation_func': 'not-a-registered-activation'}})
    with pytest.raises(ValueError, match='unexpected builder'):
        cfg.builder = base.builder
    # Generic deserialization must not bypass the subclass-specific guard.
    with pytest.raises(ValueError, match='unexpected builder'):
        ModelConfig.from_dict({**data, '_builder_': base.builder})
    cfg.qsa_query_chunk = 0
    with pytest.raises(ValueError, match='positive integer'):
        builder_module.FlashNextVLModelBuilder(cfg).build_model('unused')
    with pytest.raises(TypeError, match='explicit serializable config'):
        builder_module.FlashNextVLModelBuilder(base).build_model('unused')


def restore_in_fresh_process(path, run_path):
    data = yaml.safe_load(Path(path).read_text())
    # Default pinned allowlist must reject the app target until trusted setup.
    with pytest.raises(InstantiationException, match='not in the allowlist'):
        FlashNextVLModelConfig.from_dict(data)
    register_flash_next_config_targets()
    config = FlashNextVLModelConfig.from_dict(data)
    assert type(config) is FlashNextVLModelConfig
    assert config.qsa_query_chunk == 32
    assert config.get_builder_cls() is builder_module.FlashNextVLModelBuilder
    builder_module.build_flash_next_vl_model = lambda config, group, **kwargs: (group, kwargs['query_chunk'])
    assert config.get_builder_cls()(config).build_model('fresh-process') == ('fresh-process', 32)
    # ConfigContainer.from_yaml uses instantiate, not the model's from_dict.
    native = instantiate(sanitize_dataclass_config(data), mode=InstantiationMode.STRICT)
    assert type(native) is FlashNextVLModelConfig
    assert native.get_builder_cls() is builder_module.FlashNextVLModelBuilder
    assert native.qsa_query_chunk == 32
    assert callable(native.transformer.activation_func)
    run = PretrainConfigContainer.from_yaml(str(run_path), mode=InstantiationMode.STRICT)
    assert type(run.model) is FlashNextVLModelConfig
    assert run.model.get_builder_cls() is builder_module.FlashNextVLModelBuilder
    assert run.model.qsa_query_chunk == 32
    assert callable(run.model.transformer.activation_func)
    print('fresh process restored trusted builder and qsa_query_chunk=32', flush=True)


if __name__ == '__main__' and len(sys.argv) == 4 and sys.argv[1] == '--restore':
    restore_in_fresh_process(sys.argv[2], sys.argv[3])


def test_packed_shortcut_config_is_serialized_and_validated(base):
    register_flash_next_config_targets()
    enabled = flash_next_config_from_hf(base, query_chunk=32, packed_shortcut=True)
    restored = FlashNextVLModelConfig.from_dict(enabled.as_dict())
    assert restored.qsa_packed_shortcut is True
    for bad in (None, 1, 'true'):
        with pytest.raises(ValueError, match='boolean'):
            flash_next_config_from_hf(base, query_chunk=32, packed_shortcut=bad)
