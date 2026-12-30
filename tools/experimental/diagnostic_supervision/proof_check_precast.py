from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os

if not __debug__:
    raise RuntimeError('optimized Python forbidden for proof and recipe checks')

from megatron.training.callbacks import CallbackManager
from qwen_sft.config import load_run_settings
from qwen_sft.megatron.callbacks import ActionTrainCallback
from qwen_sft.megatron.flash_next.fresh_replay import _validate_replay_algorithm_binding
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from qwen_sft.megatron.flash_next.mfu_window import install_window_callbacks, window_from_environment
from qwen_sft.megatron.flash_next.verified_import import validate_proof_local
from qwen_sft.megatron.recipe import build_recipe
from qwen_sft.train import _verify_megatron

run = Path(os.environ['FLASH_FINAL_RUN'])
source = Path(os.environ['FLASH_INITIAL_DIR'])
init, proof = source / 'checkpoint', source / 'verified-import-proof.json'
cfg = load_run_settings(run / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
from qwen_sft.megatron.flash_next.qsa_native import dense_implicit_enabled, precast_teacher_enabled
assert os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT'] in ('0', '1')
assert dense_implicit_enabled() == (os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT'] == '1')
precast_mode = os.environ.get('QWEN_FLASH_QSA_PRECAST_TEACHER')
if precast_mode not in ('0', '1'):
    raise ValueError('explicit QSA precast mode required by proof gate')
if precast_teacher_enabled() != (precast_mode == '1'):
    raise ValueError('precast gate differs from runtime')
if precast_teacher_enabled() and not dense_implicit_enabled():
    raise ValueError('precast requires dense implicit diagnostic')
assert cfg.train.train_iters == 60 and cfg.gradient_accumulation(16) == 4
assert cfg.train.cpu_optimizer_bucket_bytes == 3221225472
assert not cfg.train.cpu_optimizer_pageable_master and not cfg.train.flash_streaming_dcp
os.environ.update(RANK='0', LOCAL_RANK='0', LOCAL_WORLD_SIZE='8')
with TemporaryDirectory(prefix='flash-ga2-proof-local-', dir='/tmp') as tmp:
    out = Path(tmp) / 'training'
    args = SimpleNamespace(no_checkpoint=True, init=init, resume=None, validate_config=False,
        stop_after_save=None, stop_after_step=60, import_proof=proof, out=out,
        diagnostic_local_output=True)
    policy = MemoryDiagnostic.from_args(args, cfg)
    assert policy.local_output
    _verify_megatron()
    imported = validate_proof_local(proof, checkpoint=init, source=cfg.model.hf_path)
    _validate_replay_algorithm_binding(imported)
    native = build_recipe(cfg, out, init=init, import_proof=proof, stop_iteration=60)
    assert native.dist.distributed_timeout_minutes == 1440
    assert native.dist.distributed_timeout_seconds_after_init == 21600
    native.checkpoint.save = None
    callback = ActionTrainCallback(native.data.dataset._runtime, out, None, memory_diagnostic=True,
                                   flash_mfu_interval=1)
    window = window_from_environment({'QWEN_FLASH_MFU_WINDOW': '10:59',
                                      'QWEN_FLASH_MFU_SESSION': 'ga4-preflight'},
                                     callback=callback, out=out, settings=cfg, resume_iteration=None,
                                     diagnostic_stop_step=60)
    callbacks = install_window_callbacks(callback, window, CallbackManager)
    policy.validate_runtime(native, callbacks)
    native.validate()
print('GA4 BF16 PROOF, QSA MODE, NO-SAVE MFU WINDOW AND RECIPE PREFLIGHT PASS')
