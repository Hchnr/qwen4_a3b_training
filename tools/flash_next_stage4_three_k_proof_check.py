"""CPU-only 3K recipe and verified-import proof check, not run admission."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os


def check(*, run, init, proof, steps=60):
    if not __debug__:
        raise RuntimeError('optimized Python forbidden')
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.callbacks import ActionTrainCallback
    from qwen_sft.megatron.flash_next.fresh_replay import _validate_replay_algorithm_binding
    from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
    from qwen_sft.megatron.flash_next.qsa_native import dense_implicit_enabled
    from qwen_sft.megatron.flash_next.verified_import import validate_proof_local
    from qwen_sft.megatron.recipe import build_recipe
    from qwen_sft.train import _verify_megatron
    from tools.flash_next_stage4_three_k_loader import source_settings_for_3k_variant

    run, init, proof = map(Path, (run, init, proof))
    if type(steps) is not int or not 1<=steps<=60:raise ValueError('diagnostic steps rejected')
    ga = int(os.environ.get('FLASH_THREE_K_GA','2'))
    if ga not in (2,4):raise ValueError('research accumulation rejected')
    cfg = load_run_settings(run / f'configs/run/flash_next_16gpu_3k_frozen_engram_bucketed_ga{ga}_research.toml')
    source_settings_for_3k_variant(cfg, 'B')
    if (cfg.train.train_iters != 60 or cfg.gradient_accumulation(16) != ga
            or cfg.train.precision != 'bf16' or cfg.train.fp8 is not None or cfg.train.fp8_param
            or cfg.parallel.ep != 8 or cfg.train.cpu_optimizer_bucket_bytes != 3221225472
            or cfg.train.cpu_optimizer_pageable_master or cfg.train.flash_streaming_dcp):
        raise ValueError('3K recipe rejected')
    mode = os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT')
    if (mode not in ('0', '1') or dense_implicit_enabled() != (mode == '1')
            or os.environ.get('QWEN_FLASH_QSA_PRECAST_TEACHER') != '0'):
        raise ValueError('3K QSA mode rejected')
    os.environ.update(RANK='0', LOCAL_RANK='0', LOCAL_WORLD_SIZE='8')
    with TemporaryDirectory(prefix='flash-three-k-proof-', dir='/tmp') as tmp:
        out = Path(tmp) / 'training'
        args = SimpleNamespace(no_checkpoint=True, init=init, resume=None, validate_config=False,
            stop_after_save=None, stop_after_step=steps, import_proof=proof, out=out,
            diagnostic_local_output=True)
        policy = MemoryDiagnostic.from_args(args, cfg)
        _verify_megatron()
        imported = validate_proof_local(proof, checkpoint=init, source=cfg.model.hf_path)
        _validate_replay_algorithm_binding(imported)
        native = build_recipe(cfg, out, init=init, import_proof=proof, stop_iteration=steps)
        if (native.dist.distributed_timeout_minutes != 1440
                or native.dist.distributed_timeout_seconds_after_init != 21600):
            raise ValueError('distributed timeout rejected')
        native.checkpoint.save = None
        callback = ActionTrainCallback(native.data.dataset._runtime, out, None, memory_diagnostic=True,
                                       flash_mfu_interval=1)
        policy.validate_runtime(native, [callback])
        native.validate()


if __name__ == '__main__':
    check(run=os.environ['FLASH_FINAL_RUN'], init=os.environ['FLASH_INITIAL_CHECKPOINT'],
          proof=os.environ['FLASH_IMPORT_PROOF'],steps=int(os.environ.get('FLASH_DIAGNOSTIC_STEPS','60')))
    print('3K BF16 PROOF AND NO-SAVE RECIPE PREFLIGHT PASS')
