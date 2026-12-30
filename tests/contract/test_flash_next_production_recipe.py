"""Exercise the real HF-derived configuration and the production hook path."""
from pathlib import Path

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
        assert cfg.dist.distributed_timeout_minutes == 24 * 60
        assert cfg.dist.distributed_timeout_seconds_after_init == 6 * 60 * 60
        assert not cfg.logger.log_throughput and not cfg.logger.log_throughput_to_tensorboard
        cfg.validate()
    assert fresh.model.pre_wrap_hooks[-1].keywords['verified_import_proof'] == tmp_path / 'proof'
    assert resume.model.pre_wrap_hooks[-1].keywords['init'] is None
    assert resume.checkpoint.load == str(tmp_path / 'resume')


def test_streaming_dcp_recipe_installs_pinned_manager_only_when_enabled(tmp_path):
    from dataclasses import replace
    from megatron.training.checkpoint_manager import create_checkpoint_manager
    from qwen_sft.megatron.flash_next.streaming_dcp import StreamingCheckpointManager

    settings = load_run_settings(CONFIG)
    if not Path(settings.model.hf_path).exists():
        pytest.skip('pinned HF model assets are unavailable')
    normal = build_recipe(settings, tmp_path, resume_checkpoint=tmp_path / 'resume', resume_iteration=1)
    enabled = replace(settings, train=replace(settings.train, flash_streaming_dcp=True))
    enabled.validate()
    configured = build_recipe(enabled, tmp_path, resume_checkpoint=tmp_path / 'resume', resume_iteration=1)
    assert normal.checkpoint.custom_manager_class is None
    assert configured.checkpoint.custom_manager_class == (
        'qwen_sft.megatron.flash_next.streaming_dcp.StreamingCheckpointManager')
    assert configured.checkpoint.ckpt_format == 'fsdp_dtensor' and not configured.checkpoint.async_save
    configured.validate()
    assert isinstance(create_checkpoint_manager(configured.checkpoint), StreamingCheckpointManager)


def test_native_manager_calls_scoped_writer_and_restores_on_error(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    import torch.distributed.checkpoint as dcp
    from megatron.training import checkpointing
    from megatron.training.checkpoint_manager import CheckpointSaveContext
    from qwen_sft.megatron.flash_next.streaming_dcp import StreamingCheckpointManager, StreamingFileSystemWriter

    manager = StreamingCheckpointManager(SimpleNamespace(ckpt_format='fsdp_dtensor', async_save=False))
    ctx = CheckpointSaveContext(iteration=1, model=[], optimizer=None, opt_param_scheduler=None,
                                num_floating_point_operations_so_far=0)
    path = tmp_path / 'native-manager-stub'
    observed = []
    def save_stub(*args, **kwargs):
        writer = checkpointing.torch.distributed.checkpoint.FileSystemWriter(path)
        assert type(writer) is StreamingFileSystemWriter
        assert dcp.FileSystemWriter is not StreamingFileSystemWriter
        observed.append(args[0])
        dcp.save({'value': torch.arange(9)}, storage_writer=writer)
    monkeypatch.setattr(checkpointing, 'save_checkpoint', save_stub)
    manager.save(ctx)
    assert observed == [1] and checkpointing.torch is torch
    state = {'value': torch.empty(9, dtype=torch.int64)}
    dcp.load(state, checkpoint_id=path)
    assert torch.equal(state['value'], torch.arange(9))
    def fail_stub(*args, **kwargs):
        raise RuntimeError('injected save error')
    monkeypatch.setattr(checkpointing, 'save_checkpoint', fail_stub)
    with pytest.raises(RuntimeError, match='injected save error'):
        manager.save(ctx)
    assert checkpointing.torch is torch
    with pytest.raises(ValueError, match='persistent'):
        manager.save(CheckpointSaveContext(iteration=1, model=[], optimizer=None, opt_param_scheduler=None,
                                          num_floating_point_operations_so_far=0, non_persistent_ckpt=True))
