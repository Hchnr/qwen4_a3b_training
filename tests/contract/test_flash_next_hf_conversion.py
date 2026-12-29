"""Pinned full-model conversion rejects unsafe requests before model allocation."""

from types import SimpleNamespace

import pytest

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge')
from qwen_sft.megatron.flash_next import hf_conversion


class Settings:
    def __init__(self, source):
        self.model = SimpleNamespace(is_flash_next=True, hf_path=source, hf_revision='pinned')

    def validate(self):
        return None


@pytest.mark.parametrize('bad', ['topology', 'checkpoint_in_source', 'checkpoint_exists',
                                  'missing_parent', 'asset_hash', 'inventory', 'free_space'])
def test_invalid_request_fails_before_model_construction(tmp_path, monkeypatch, bad):
    source = tmp_path / 'hf'
    source.mkdir()
    output = tmp_path / 'new-checkpoint'
    settings = Settings(source)
    monkeypatch.setattr(hf_conversion, 'validate_flash_next_import_topology', lambda _pg: None)
    monkeypatch.setattr(hf_conversion, 'verify_model_assets', lambda *_: {'config.json': 'ok'})
    monkeypatch.setattr(hf_conversion, 'inspect_weights', lambda _: {
        **{f'mtp.{i}': SimpleNamespace(size=1) for i in range(31)},
        **{f'other.{i}': SimpleNamespace(size=1) for i in range(1627)},
    })
    monkeypatch.setattr(hf_conversion, 'build_flash_next_vl_model',
                        lambda *_a, **_kw: pytest.fail('model construction must not begin'))
    if bad == 'topology':
        def wrong_group(_pg):
            raise ValueError('wrong WORLD')
        monkeypatch.setattr(hf_conversion, 'validate_flash_next_import_topology', wrong_group)
    elif bad == 'checkpoint_in_source':
        output = source / 'checkpoint'
    elif bad == 'checkpoint_exists':
        output.mkdir()
    elif bad == 'missing_parent':
        output = tmp_path / 'absent' / 'checkpoint'
    elif bad == 'asset_hash':
        def bad_hash(*_args):
            raise ValueError('asset hash mismatch')
        monkeypatch.setattr(hf_conversion, 'verify_model_assets', bad_hash)
    elif bad == 'free_space':
        monkeypatch.setattr(hf_conversion.shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    else:
        monkeypatch.setattr(hf_conversion, 'inspect_weights', lambda _: {'mtp.only': None})
    with pytest.raises(ValueError):
        hf_conversion.import_pinned_flash_next_model(settings, SimpleNamespace(), initial_checkpoint=output)
    assert not (output.exists() and bad != 'checkpoint_exists')


def test_input_checkpoint_path_type_is_checked_before_model_construction(tmp_path, monkeypatch):
    source = tmp_path / 'hf'
    source.mkdir()
    monkeypatch.setattr(hf_conversion, 'validate_flash_next_import_topology', lambda _pg: None)
    with pytest.raises(TypeError, match='checkpoint path'):
        hf_conversion.import_pinned_flash_next_model(Settings(source), SimpleNamespace(), initial_checkpoint=3)
