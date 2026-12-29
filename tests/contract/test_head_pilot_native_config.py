"""Real CLI parser and native recipe config; no model creation or GPU training."""
import copy
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('Q35_HEAD_NATIVE_CONFIG') != '1', reason='explicit pinned native config audit')


def test_cli_real_native_config_and_fail_closed(tmp_path):
    from qwen_sft.train import parse_args, _apply_checkpoint_cli
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe
    from qwen_sft.megatron.callbacks import ActionTrainCallback
    from qwen_sft.megatron.head_residency_integration import validate_runtime_paths, validate_initial_weights

    config = Path(os.environ['Q35_HEAD_PILOT_CONFIG'])
    init = Path(os.environ['Q35_HEAD_PILOT_INIT'])
    argv = ['train', '--config', str(config), '--out', str(tmp_path / 'out'),
            '--init', str(init), '--no-checkpoint']
    with patch.object(sys, 'argv', argv):
        args = parse_args()
    assert args.init == init and args.no_checkpoint and not args.resume
    cfg = build_recipe(load_run_settings(config), args.out, init=args.init)
    callback = ActionTrainCallback.__new__(ActionTrainCallback)
    with pytest.raises(ValueError, match='forbids checkpoint'):
        validate_runtime_paths(cfg, [callback])
    _apply_checkpoint_cli(cfg, args)
    assert cfg.checkpoint.save is None and cfg.checkpoint.load is None
    assert cfg.checkpoint.pretrained_checkpoint is None
    validate_runtime_paths(cfg, [callback])
    validate_initial_weights(cfg)
    assert not cfg.model.transformer.perform_initialization
    path = Path(os.environ['Q35_HEAD_CONFIG_AUDIT'])
    path.write_text(json.dumps(cfg.to_dict(), indent=2, default=str) + '\n')
    from qwen_sft.megatron.fsdp import prepare_fsdp_model
    hooks = [h for h in cfg.model.pre_wrap_hooks if getattr(h, 'func', None) is prepare_fsdp_model]
    assert len(hooks) == 1 and hooks[0].keywords['init'] == init
    cfg.model.pre_wrap_hooks.remove(hooks[0])
    with pytest.raises(ValueError, match='exactly one'):
        validate_initial_weights(cfg)
    cfg.model.pre_wrap_hooks.append(hooks[0])
    cfg.model.transformer.perform_initialization = True
    with pytest.raises(ValueError, match='random initialization'):
        validate_initial_weights(cfg)
    cfg.model.transformer.perform_initialization = False
    cfg.checkpoint.load = str(init)
    with pytest.raises(ValueError, match='forbids checkpoint'):
        validate_runtime_paths(cfg, [callback])
    with patch.object(sys, 'argv', argv + ['--resume', str(init)]), pytest.raises(SystemExit):
        parse_args()
