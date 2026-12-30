from dataclasses import replace
from pathlib import Path

import pytest

from qwen_sft.config import load_run_settings


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'configs/run'


def test_selective_recompute_is_opt_in_and_resume_identity_changes():
    from qwen_sft.train import _run_snapshot

    base = load_run_settings(RUNS / 'flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    assert base.model.freeze_ngram_embeddings and base.train.flash_next_eager_layer is None
    # Captured from the same unmodified config implementation before adding this field.
    assert base.fingerprint == 'ac022417b148893ca809e5f40e39a4d1c9187af7e6fa4247432e9fc4ac0ad5e7'
    default_snapshot = _run_snapshot(base, 16)
    assert 'flash_next_eager_layer' not in default_snapshot['settings']['train']
    for layer in (0, 3, 47):
        selected = replace(base, train=replace(base.train, flash_next_eager_layer=layer))
        selected.validate()
        assert selected.fingerprint != base.fingerprint
        snapshot = _run_snapshot(selected, 16)
        assert snapshot['settings']['train']['flash_next_eager_layer'] == layer
        # The existing strict resume identity comparison sees the explicit choice.
        assert snapshot != default_snapshot

    # The original trainable-table configuration is also valid full-parameter SFT.
    trainable = load_run_settings(RUNS / 'flash_next_16gpu_2k.toml')
    replace(trainable, train=replace(trainable.train, flash_next_eager_layer=0)).validate()


def test_selective_layer_is_read_from_toml(tmp_path):
    path = tmp_path / 'selective.toml'
    path.write_text(f'include = ["{RUNS / "flash_next_16gpu_2k_frozen_engram_bucketed.toml"}"]\n'
                    '[train]\nflash_next_eager_layer = 0\n')
    settings = load_run_settings(path)
    assert settings.model.freeze_ngram_embeddings and settings.train.flash_next_eager_layer == 0
    settings.validate()


@pytest.mark.parametrize('layer', [True, -1, 1, 48, 1.5, '0', [0]])
def test_selective_recompute_rejects_invalid_layer(layer):
    base = load_run_settings(RUNS / 'flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    with pytest.raises(ValueError, match='flash_next_eager_layer'):
        replace(base, train=replace(base.train, flash_next_eager_layer=layer)).validate()


def test_selective_recompute_rejects_unrelated_models_and_disabled_recompute():
    base = load_run_settings(RUNS / 'flash_next_16gpu_2k_frozen_engram_bucketed.toml')
    with pytest.raises(ValueError, match='flash_next_eager_layer'):
        replace(base, train=replace(base.train, activation_recompute=False, flash_next_eager_layer=0)).validate()
    old = load_run_settings(RUNS / 'debug8.toml')
    with pytest.raises(ValueError, match='flash_next_eager_layer'):
        replace(old, train=replace(old.train, activation_recompute=True, flash_next_eager_layer=0)).validate()
