from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import argparse
import sys

from megatron.training.callbacks import CallbackManager
from qwen_sft.config import load_run_settings
from qwen_sft.megatron.callbacks import ActionTrainCallback
from qwen_sft.megatron.flash_next.fresh_replay import _validate_replay_algorithm_binding
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from qwen_sft.megatron.flash_next.mfu_window import install_window_callbacks, window_from_environment
from qwen_sft.megatron.flash_next.verified_import import validate_proof_local
from qwen_sft.megatron.recipe import build_recipe
from qwen_sft.train import _verify_megatron

if sys.flags.optimize:
    raise RuntimeError('Python assertions must be enabled for proof and recipe validation')

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=Path, required=True)
parser.add_argument('--init', type=Path, required=True)
parser.add_argument('--proof', type=Path, required=True)
parser.add_argument('--ga', type=int, choices=(1, 2), required=True)
parser.add_argument('--steps', type=int, choices=(12, 60), default=60)
args_cli = parser.parse_args()
init, proof = args_cli.init, args_cli.proof
cfg = load_run_settings(args_cli.config)
if cfg.train.qsa_packed_shortcut:
    raise ValueError('the first 4K proof requires the original QSA path')
fingerprints = {1: '5f82e1f9e7b836287576ef53f2d62dd5c6c82e3d254f0e1fbcae08a041802a7d',
                2: '55957cd38fb5a31d0709038c9d27306fd5185b136ca76780e5571f86209ffa02'}
if cfg.fingerprint != fingerprints[args_cli.ga]:
    raise ValueError('native 4K resolved settings differ from the pinned recipe')
assert cfg.train.train_iters == 60 and cfg.gradient_accumulation(16) == args_cli.ga
assert cfg.sft.sequence_length == 4096 and cfg.sft.max_sequence_length == 4096
assert cfg.data.mode == 'fixed' and cfg.data.flash_context_mode == 'native'
assert cfg.sft.packing and cfg.sft.fixed_length_padding
assert cfg.train.precision == 'bf16' and cfg.model.freeze_ngram_embeddings
assert cfg.train.cpu_optimizer_bucket_bytes == 3221225472
assert not cfg.train.cpu_optimizer_pageable_master and not cfg.train.flash_streaming_dcp
os.environ.update(RANK='0', LOCAL_RANK='0', LOCAL_WORLD_SIZE='8')
with TemporaryDirectory(prefix='flash-native4k-proof-local-', dir='/tmp') as tmp:
    out = Path(tmp) / 'training'
    args = SimpleNamespace(no_checkpoint=True, init=init, resume=None, validate_config=False,
        stop_after_save=None, stop_after_step=args_cli.steps, import_proof=proof, out=out,
        diagnostic_local_output=True)
    policy = MemoryDiagnostic.from_args(args, cfg)
    assert policy.local_output
    _verify_megatron()
    imported = validate_proof_local(proof, checkpoint=init, source=cfg.model.hf_path)
    _validate_replay_algorithm_binding(imported)
    native = build_recipe(cfg, out, init=init, import_proof=proof, stop_iteration=args_cli.steps)
    assert native.dist.distributed_timeout_minutes == 1440
    assert native.dist.distributed_timeout_seconds_after_init == 21600
    native.checkpoint.save = None
    callback = ActionTrainCallback(native.data.dataset._runtime, out, None, memory_diagnostic=True,
                                   flash_mfu_interval=1)
    if args_cli.steps == 60:
        window = window_from_environment({'QWEN_FLASH_MFU_WINDOW': '10:59',
                                          'QWEN_FLASH_MFU_SESSION': 'native4k-preflight'},
                                         callback=callback, out=out, settings=cfg, resume_iteration=None,
                                         diagnostic_stop_step=60)
        callbacks = install_window_callbacks(callback, window, CallbackManager)
    else:
        callbacks = [callback]
    policy.validate_runtime(native, callbacks)
    native.validate()
print('NATIVE4K BF16 IMPORT PROOF AND NO-SAVE RECIPE PREFLIGHT PASS; DATA AND GPU ARE NOT TESTED')
