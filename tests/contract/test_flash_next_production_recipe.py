"""Exercise the real HF-derived configuration and the production hook path."""
from pathlib import Path
from dataclasses import replace

import pytest

pytest.importorskip('megatron.bridge')

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
from qwen_sft.megatron.recipe import build_recipe


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram.toml'


def test_real_recipe_uses_only_one_checked_frozen_preparation_for_fresh_and_resume(tmp_path):
    settings = load_run_settings(CONFIG)
    if not Path(settings.model.hf_path).exists():
        pytest.skip('pinned HF model assets are unavailable')
    with pytest.raises(ValueError, match='requires an independent import proof'):
        build_recipe(settings, tmp_path, init=tmp_path / 'initial')
    fresh = build_recipe(settings, tmp_path, init=tmp_path / 'initial', import_proof=tmp_path / 'proof')
    resume = build_recipe(settings, tmp_path, resume_checkpoint=tmp_path / 'resume', resume_iteration=1)
    for cfg in (fresh, resume):
        hooks = [hook for hook in cfg.model.pre_wrap_hooks
                 if getattr(hook, 'func', None) is prepare_flash_next_fsdp_model]
        assert len(hooks) == 1
        assert hooks[0].keywords['expected_frozen_engram'] is True
        assert hooks[0].keywords['dedicated_frozen_lookup_group'] is True
        assert cfg.checkpoint.pretrained_checkpoint is None
        assert cfg.checkpoint.ckpt_format == 'fsdp_dtensor'
        assert not cfg.logger.log_throughput and not cfg.logger.log_throughput_to_tensorboard
        cfg.validate()
    assert fresh.model.pre_wrap_hooks[-1].keywords['verified_import_proof'] == tmp_path / 'proof'
    assert resume.model.pre_wrap_hooks[-1].keywords['init'] is None
    assert resume.checkpoint.load == str(tmp_path / 'resume')


@pytest.mark.parametrize('prefetch', [None, 0, 128_000_000, 350_000_000])
def test_real_recipe_propagates_explicit_mfsdp_prefetch(tmp_path, prefetch):
    settings = load_run_settings(CONFIG)
    if not Path(settings.model.hf_path).exists():
        pytest.skip('pinned HF model assets are unavailable')
    settings = replace(settings, train=replace(settings.train, flash_fsdp_prefetch_elements=prefetch))
    settings.validate()
    cfg = build_recipe(settings, tmp_path, init=tmp_path / 'initial', import_proof=tmp_path / 'proof')
    assert cfg.ddp.suggested_communication_unit_size == prefetch
    cfg.validate()
