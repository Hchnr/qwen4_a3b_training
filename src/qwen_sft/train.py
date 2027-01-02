"""Launch the native Megatron Qwen vision-language Action58 training loop."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
from contextlib import ExitStack, nullcontext
from functools import partial
from importlib import metadata
from itertools import accumulate
from math import lcm
from pathlib import Path

from qwen_sft.assets import MEGATRON_REVISION, sha256_file
from qwen_sft.checkpoint import load_completion, prepare_resume_checkpoint
from qwen_sft.config import load_run_settings


def _verify_megatron() -> Path:
    import megatron.bridge
    import megatron.core
    import megatron.training

    roots = {Path(module.__file__).resolve().parents[2]
             for module in (megatron.bridge, megatron.core, megatron.training)}
    if len(roots) != 1:
        raise RuntimeError("Megatron Core, Bridge and training must come from one checkout")
    root = roots.pop()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip()
    if revision != MEGATRON_REVISION or dirty:
        raise RuntimeError(f"Expected the clean pinned Megatron checkout {MEGATRON_REVISION}")
    return root


def _run_snapshot(settings, world_size: int) -> dict:
    package = Path(__file__).resolve().parent
    sources = [(str(path.relative_to(package)), sha256_file(path)) for path in sorted(package.rglob("*.py"))]
    packages = {}
    for name in (
        "torch", "transformer-engine", "transformers", "numpy", "pyarrow", "av", "tiktoken", "xgrammar",
        "triton", "flash-linear-attention", "fla-core", "tilelang", "apache-tvm-ffi",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    if settings.train.cut_cross_entropy:
        from cut_cross_entropy import __version__ as cce_version

        packages["cut-cross-entropy"] = cce_version
    # Normalize TOML lists and tuples before comparing with the saved JSON snapshot.
    return {
        "settings": json.loads(json.dumps(settings.snapshot_dict())), "config_sha256": settings.fingerprint,
        "world_size": world_size,
        **({"qsa_dense_implicit": True}
           if settings.model.is_flash_next and __import__(
               'qwen_sft.megatron.flash_next.qsa_native', fromlist=['dense_implicit_enabled']
           ).dense_implicit_enabled() else {}),
        **({"frozen_engram_lookup_group": "dedicated_world"}
           if settings.model.is_flash_next and settings.model.freeze_ngram_embeddings else {}),
        **({"backend": "torch_fsdp2"} if settings.parallel.torch_fsdp2 else {}),
        "gradient_accumulation": settings.gradient_accumulation(settings.ordinary_dp_size(world_size)),
        "megatron_revision": MEGATRON_REVISION, "packages": packages,
        "fla_tilelang": os.environ.get("FLA_TILELANG"),
        "code_sha256": hashlib.sha256(json.dumps(sources).encode()).hexdigest(),
    }


def _validate_resume_snapshot(saved, current, from_code_sha=None, to_code_sha=None):
    if from_code_sha is None and to_code_sha is None:
        if saved != current:
            raise ValueError("Run settings, topology, code or packages differ from the original run")
        return
    if (saved.get("code_sha256") != from_code_sha or current.get("code_sha256") != to_code_sha
            or current.get("settings", {}).get("data", {}).get("dialogue") is None
            or current.get("backend") != "torch_fsdp2"):
        raise ValueError("Checkpoint policy migration requires the approved source digests and dialogue FSDP2")
    policy_fields = {"save_interval", "checkpoint_keep_last", "checkpoint_keep_every"}
    if not policy_fields <= current["settings"]["train"].keys():
        raise ValueError("Checkpoint policy migration requires an explicit interval and retention policy")

    def replay_contract(snapshot):
        settings = snapshot["settings"]
        return {
            **{key: value for key, value in snapshot.items()
               if key not in {"settings", "code_sha256", "config_sha256"}},
            "settings": {**settings, "train": {key: value for key, value in settings["train"].items()
                                                if key not in policy_fields}},
        }

    if replay_contract(saved) != replay_contract(current):
        raise ValueError("Checkpoint policy migration cannot change the training replay contract")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--init", type=Path, help="Bridge-imported and checked VL weights")
    source.add_argument("--resume", type=Path, help="Resume this run from its latest completed iteration")
    source.add_argument("--validate-config", action="store_true", help="Check the pinned native recipe without CUDA")
    parser.add_argument("--resume-checkpoint-policy-from-code-sha", help="Approved original source SHA-256")
    parser.add_argument("--resume-checkpoint-policy-to-code-sha", help="Approved replacement source SHA-256")
    parser.add_argument("--import-proof", type=Path, help="Independent Flash-Next fresh-import proof")
    parser.add_argument("--native-fault-diagnostics", action="store_true",
                        help="Preload TileLang and install Python fault diagnostics")
    parser.add_argument("--validate-world-size", type=int, help="World size to use for configuration validation")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--stop-after-save", type=int)
    stop.add_argument("--stop-after-step", type=int)
    parser.add_argument("--no-checkpoint", action="store_true", help="Measure a fresh run without writing checkpoints")
    parser.add_argument("--memory-diagnostic", action="store_true",
                        help="Non-resumable fresh Flash-Next diagnostic; never writes a checkpoint")
    parser.add_argument("--diagnostic-local-output", action="store_true",
                        help="Use independently created node-local /tmp output for a no-save diagnostic")
    args = parser.parse_args(argv)
    policy_digests = (args.resume_checkpoint_policy_from_code_sha, args.resume_checkpoint_policy_to_code_sha)
    if any(value is not None for value in policy_digests) and (
        args.resume is None or any(value is None or re.fullmatch(r"[0-9a-f]{64}", value) is None
                                   for value in policy_digests)
    ):
        parser.error("Checkpoint policy migration requires --resume and both lowercase SHA-256 digests")
    if args.import_proof is not None and args.init is None:
        parser.error("--import-proof requires --init")
    if args.validate_world_size is not None:
        if not args.validate_config:
            parser.error("--validate-world-size requires --validate-config")
        if args.validate_world_size < 1:
            parser.error("--validate-world-size must be positive")
    return args


def _enable_native_fault_diagnostics():
    # tvm_ffi installs a process-wide SIGSEGV handler at import time. Enable
    # faulthandler after loading it so a subsequent crash can include Python
    # stacks. This is diagnostic instrumentation and changes import timing.
    import faulthandler
    import tilelang  # noqa: F401
    import tvm_ffi  # noqa: F401

    faulthandler.enable(all_threads=True)


def _diagnostic_chunked_ce_rows(settings, diagnostic, environ):
    """Permit the experimental native-CE recomputation only in a guarded run."""
    if 'QWEN_FLASH_CE_CHUNK_TOKENS' not in environ:
        return None
    from qwen_sft.megatron.flash_next.chunked_ce import configured_chunk_rows

    rows = configured_chunk_rows(environ)
    if (not settings.model.is_flash_next or diagnostic is None or not diagnostic.local_output
            or settings.parallel.tp != 1):
        raise ValueError('chunked CE requires a local no-save Flash-Next TP1 diagnostic')
    return rows


def _diagnostic_head_recompute(settings, diagnostic, environ, ce_chunk_rows):
    from qwen_sft.megatron.flash_next.head_recompute import head_recompute_enabled
    if not head_recompute_enabled(environ):
        return False
    if (not settings.model.is_flash_next or diagnostic is None or not diagnostic.local_output
            or settings.parallel.tp != 1 or ce_chunk_rows != 64):
        raise ValueError('head recompute requires node-local no-save Flash-Next TP1 CE64 diagnostic')
    return True


def main() -> None:
    args = parse_args()
    settings = load_run_settings(args.config)
    dialogue = settings.data.dialogue
    epoch_boundaries = ()
    if dialogue is not None and dialogue.plan is not None:
        from qwen_sft.data.bfd import read_bfd_plan_manifest

        plan, _ = read_bfd_plan_manifest(dialogue.plan, expected_sha256=dialogue.plan_sha256)
        if settings.model.is_qwen4 and plan.get("identity", {}).get("model_revision") != settings.model.hf_revision:
            raise ValueError("Qwen4 dialogue training requires a plan measured with its own processor")
        if plan["updates"] != settings.train.train_iters:
            raise ValueError("Set train_iters to the verified dialogue plan's full update count")
        epoch_boundaries = tuple(accumulate(plan["epochs"]))
    if args.native_fault_diagnostics and not settings.model.is_flash_next:
        raise ValueError('native fault diagnostics are restricted to Flash-Next')
    out = args.out.resolve()
    stop = args.stop_after_save if args.stop_after_save is not None else args.stop_after_step
    if stop is not None and not 1 <= stop <= settings.train.train_iters:
        raise ValueError("Requested stop iteration is outside the fixed training horizon")
    if (args.stop_after_save is not None and args.stop_after_save != settings.train.train_iters
            and args.stop_after_save not in epoch_boundaries
            and args.stop_after_save % settings.train.save_interval):
        raise ValueError("--stop-after-save must select a scheduled save iteration")
    if args.resume and args.resume.resolve(strict=True) != out:
        raise ValueError("Strict resume requires the original path for --out and --resume")
    if args.no_checkpoint and (args.resume or args.stop_after_save is not None):
        raise ValueError("--no-checkpoint cannot be used with --resume or --stop-after-save")
    diagnostic = None
    diagnostic_mfu = None
    if args.memory_diagnostic:
        from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic

        diagnostic = MemoryDiagnostic.from_args(args, settings)
        if 'QWEN_FLASH_MFU_WINDOW' in os.environ or 'QWEN_FLASH_MFU_SESSION' in os.environ:
            from qwen_sft.megatron.flash_next.mfu_window import window_from_environment

            if not diagnostic.local_output or os.environ.get('QWEN_FLASH_MFU_INTERVAL') != '1':
                raise ValueError('diagnostic MFU window requires node-local output and per-step sampling')
            candidate = window_from_environment(os.environ, callback=None, out=out,
                                                settings=settings, resume_iteration=None,
                                                diagnostic_stop_step=diagnostic.stop_step)
            diagnostic_mfu = {'window': [candidate.first, candidate.last], 'session': candidate.session,
                              'interval': 1}
    ce_chunk_rows = _diagnostic_chunked_ce_rows(settings, diagnostic, os.environ)
    from qwen_sft.megatron.flash_next.diagnostic_threads import requested_diagnostic_threads

    diagnostic_threads = requested_diagnostic_threads()
    if diagnostic_threads is not None and (not settings.model.is_flash_next or diagnostic is None
                                           or not diagnostic.local_output or diagnostic.stop_step != 60
                                           or settings.sft.sequence_length != 2048
                                           or settings.train.global_batch_size != 64
                                           or settings.train.micro_batch_size != 1
                                           or (settings.parallel.tp, settings.parallel.pp, settings.parallel.cp,
                                               settings.parallel.ep, settings.parallel.etp) != (1, 1, 1, 8, 1)):
        raise ValueError('diagnostic OMP threads require the 60-step local 2K GA4 diagnostic')
    head_recompute = _diagnostic_head_recompute(settings, diagnostic, os.environ, ce_chunk_rows)
    if args.diagnostic_local_output and diagnostic is None:
        raise ValueError('local diagnostic output requires --memory-diagnostic')
    if settings.model.is_flash_next:
        from qwen_sft.megatron.flash_next.qsa_native import dense_implicit_enabled
        if dense_implicit_enabled() and (diagnostic is None or not diagnostic.local_output):
            raise ValueError('QSA implicit dense experiment requires node-local no-save diagnostic')
    if settings.train.cpu_optimizer_overlap_transfers and (diagnostic is None or not diagnostic.local_output):
        raise ValueError('CPU optimizer overlap is restricted to local no-save diagnostics')
    if args.no_checkpoint and settings.train.cpu_optimizer_bucket_bytes is not None and diagnostic is None:
        raise ValueError('bounded CPU optimizer requires checkpoint and progress output')
    if args.resume and (out / 'DIAGNOSTIC_NOT_RESUMABLE').exists():
        raise ValueError('memory diagnostic outputs cannot be resumed')
    if args.init and not args.init.is_dir():
        raise FileNotFoundError(args.init)
    if settings.model.is_flash_next and args.init and args.import_proof is None:
        raise ValueError("Flash-Next fresh training requires --import-proof")
    if args.import_proof and (not settings.model.is_flash_next or not args.import_proof.is_file()):
        raise ValueError("--import-proof must be an existing Flash-Next proof file")

    if settings.train.torch_fsdp2_copy_engine_all_gather and not args.validate_config:
        from qwen_sft.megatron.copy_engine import configure_copy_engine_process

        configure_copy_engine_process()

    if settings.train.torch_fsdp2_decoder_slab_all_gather and not args.validate_config:
        from qwen_sft.megatron.decoder_slab_all_gather import configure_decoder_slab_process

        if not args.no_checkpoint or args.init is None:
            raise ValueError("Decoder slab all-gather requires a fresh --init --no-checkpoint run")
        configure_decoder_slab_process()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parallel = settings.parallel
    minimum_world_size = lcm(parallel.tp * parallel.pp * parallel.cp, parallel.ep * parallel.etp * parallel.pp)
    if dialogue is not None and settings.model.is_qwen4:
        # EP8 lies inside each ordinary shard group, not alongside it.
        minimum_world_size = max(minimum_world_size * 2, settings.train.torch_fsdp2_dense_shard_size or 0)
    elif settings.train.torch_fsdp2_dense_shard_size is not None:
        minimum_world_size *= settings.train.torch_fsdp2_dense_shard_size
    world_size = (args.validate_world_size or minimum_world_size) if args.validate_config else int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if settings.data.dialogue is not None and settings.data.dialogue.plan is None and not args.validate_config:
        raise ValueError("Publish and pin the external dialogue pack plan before starting the model")
    snapshot = _run_snapshot(settings, world_size)
    if args.native_fault_diagnostics:
        snapshot['native_fault_diagnostics'] = True
    if diagnostic is not None and diagnostic.local_output:
        snapshot['diagnostic_output_mode'] = 'node-local'
    if diagnostic_mfu is not None:
        snapshot['diagnostic_mfu'] = diagnostic_mfu
    if ce_chunk_rows is not None:
        # The node-local diagnostic world gate compares this complete snapshot.
        snapshot['flash_chunked_ce_rows'] = ce_chunk_rows
    if head_recompute:
        snapshot['flash_head_recompute'] = True
    if diagnostic_threads is not None:
        import torch
        from qwen_sft.megatron.flash_next.diagnostic_threads import verify_actual_threads

        if world_size != 16:
            raise ValueError('diagnostic OMP threads require WORLD16')
        verify_actual_threads(diagnostic_threads, torch)
        snapshot['flash_diagnostic_omp_threads'] = diagnostic_threads
    checkout = _verify_megatron()
    if not args.validate_config:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Native vision-language training requires CUDA")

    from qwen_sft.megatron.recipe import build_recipe

    if args.validate_config:
        cfg = build_recipe(settings, out, validate_only=True)
        if args.no_checkpoint:
            cfg.checkpoint.save = None
        cfg.validate()
        print(json.dumps({
            **snapshot, "megatron_checkout": str(checkout),
            **({"dialogue_epoch_boundaries": epoch_boundaries} if epoch_boundaries else {}),
            "model_builder": cfg.model.get_builder_cls().__name__,
            "model_config": type(cfg.model).__name__, "native_config": cfg.to_dict(),
        }, indent=2, default=str))
        return

    local_creator = diagnostic is not None and diagnostic.local_output and int(os.environ['LOCAL_RANK']) == 0
    if args.init is not None and (rank == 0 or local_creator):
        out.mkdir(parents=True, exist_ok=False)
        if diagnostic is not None:
            (out / 'DIAGNOSTIC_NOT_RESUMABLE').write_text(
                'Fresh memory diagnostic only; no checkpoint, completion, or resume.\n')
    lock = (out / "run.lock").open("a") if rank == 0 else nullcontext()
    with lock as file:
        if file is not None:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        iteration = None
        resume_checkpoint = None
        snapshot_path = out / "run_config.json"
        if args.resume:
            _validate_resume_snapshot(
                json.loads(snapshot_path.read_text()), snapshot, args.resume_checkpoint_policy_from_code_sha,
                args.resume_checkpoint_policy_to_code_sha,
            )
            completion = load_completion(out, expected_dp_size=settings.ordinary_dp_size(world_size))
            iteration = completion.iteration
            if iteration >= settings.train.train_iters or (stop is not None and stop <= iteration):
                raise ValueError("Requested stop must follow the completed checkpoint")
            resume_checkpoint = prepare_resume_checkpoint(out, completion)
        elif rank == 0:
            snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n")

        if parallel.megatron_fsdp or parallel.torch_fsdp2:
            from qwen_sft.megatron.fsdp import pretrain_fsdp as pretrain
        else:
            from megatron.training.api import pretrain

        from qwen_sft.megatron.callbacks import ActionTrainCallback
        from qwen_sft.telemetry import TrainingTelemetry

        cfg = build_recipe(settings, out, init=args.init, resume_checkpoint=resume_checkpoint,
                           resume_iteration=iteration, stop_iteration=stop, import_proof=args.import_proof)
        if diagnostic is not None and diagnostic.local_output:
            from qwen_sft.megatron.flash_next.memory_diagnostic import verify_local_diagnostic_world

            cfg.model.pre_wrap_hooks.insert(0, partial(verify_local_diagnostic_world,
                snapshot=snapshot, init=args.init, proof=args.import_proof, output=out))
        if args.no_checkpoint:
            cfg.checkpoint.save = None
        runtime = cfg.data.dataset._runtime
        if diagnostic is not None:
            runtime._memory_diagnostic = diagnostic
        if rank == 0:
            target = out / (f"native_config_resume_{iteration}.json" if iteration else "native_config.json")
            target.write_text(json.dumps(cfg.to_dict(), indent=2, default=str) + "\n")
            if args.resume_checkpoint_policy_from_code_sha is not None:
                target = out / f"run_config_resume_{iteration}.json"
                target.write_text(json.dumps(snapshot, indent=2) + "\n")
        compiler_boundaries = nullcontext()
        if settings.train.compile:
            from qwen_sft.megatron.compile import megatron_compiler_boundaries

            compiler_boundaries = megatron_compiler_boundaries(
                tensor_parallel=parallel.tp > 1, qwen4=not settings.model.is_dense,
                recompile_limit=settings.train.dynamo_recompile_limit,
                fused_gdn_input=settings.train.fused_gdn_input,
                vision_layer_cudagraphs=settings.train.vision_layer_cudagraphs,
                torch_fsdp2=parallel.torch_fsdp2,
                qwen35_bf16=(
                    settings.model.is_dense and settings.train.precision == "bf16" and settings.train.fp8 is None
                ),
                overlap_shared_expert=settings.train.overlap_shared_expert,
                flex_dispatcher=cfg.model.transformer.moe_token_dispatcher_type == "flex",
            )
        hyper_connections = nullcontext()
        if settings.train.compile_hyper_connections:
            from qwen_sft.megatron.hyper_connections import compiled_hyper_connections

            hyper_connections = compiled_hyper_connections(
                triton_write=settings.train.triton_hc_write, joint_projection=settings.train.joint_hc_projection,
                fused_grad=settings.train.fused_hc_grad,
            )
        optimizer_boundaries = nullcontext()
        if settings.train.optimizer_cpu_offload and not settings.parallel.megatron_fsdp:
            from qwen_sft.megatron.optimizer import cpu_offload_copy_bounds

            optimizer_boundaries = cpu_offload_copy_bounds()
        host_engram = nullcontext()
        if settings.train.host_engram and not (settings.model.is_flash_next and settings.model.freeze_ngram_embeddings):
            from qwen_sft.megatron.host_engram_training import host_engram_training

            host_engram = host_engram_training(native_fsdp=parallel.megatron_fsdp,
                                               zero_weight_decay=settings.model.is_flash_next)
        telemetry = TrainingTelemetry(out, snapshot, model=settings.model, rank=rank)
        transfer = None
        completed = False
        try:
            host_vision_grid = settings.data.host_vision_grid or settings.train.vision_balance
            if settings.data.fixed_device_inputs:
                from qwen_sft.megatron.input_transfer import FixedBatchTransfer

                transfer = FixedBatchTransfer(
                    host_vision_grid=host_vision_grid, slots=settings.data.fixed_device_input_slots,
                )
            loss_reports = []
            weighted_loss_reports = [] if settings.train.loss_weighting == "sqrt" else None
            auxiliary_reports = [] if settings.model.is_flash_next else None
            batch_check = None
            if parallel.tp > 1 and not settings.data.tp_batch_broadcast:
                from qwen_sft.megatron.provider import check_tensor_parallel_batch

                batch_check = partial(check_tensor_parallel_batch, runtime, parallel.tp)
            if settings.model.is_flash_next:
                from qwen_sft.megatron.flash_next.forward_step import flash_next_forward_step

                forward_step = partial(
                    flash_next_forward_step, runtime=runtime, loss_reports=loss_reports,
                    auxiliary_reports=auxiliary_reports,
                    mtp_weight=settings.train.mtp_loss_weight, qsa_weight=settings.train.qsa_kl_weight,
                    packed_gdn_metadata=settings.train.packed_gdn_metadata,
                )
            else:
                from qwen_sft.megatron.step import action_vl_forward_step

                forward_step = partial(
                    action_vl_forward_step, loss_reports=loss_reports, batch_check=batch_check,
                    loss_weighting=settings.train.loss_weighting, weighted_loss_reports=weighted_loss_reports,
                    context_parallel_size=parallel.cp,
                    supervised_output_tp=parallel.tp if settings.train.supervised_output else None,
                    packed_gdn_metadata=settings.train.packed_gdn_metadata,
                    host_vision_grid=host_vision_grid, fixed_batch_transfer=transfer,
                    masked_head=bool(settings.train.masked_head_chunk_rows),
                )
                if settings.train.vision_layer_cudagraphs:
                    from qwen_sft.megatron.compile import vision_cudagraph_microbatches

                    forward_step = vision_cudagraph_microbatches(forward_step, cfg.model.transformer)
            callback = ActionTrainCallback(
                runtime, out, iteration, loss_reports=loss_reports,
                weighted_loss_reports=weighted_loss_reports,
                context_parallel_size=parallel.cp,
                router_metrics_interval=settings.train.router_metrics_interval, text_only=settings.model.text_only,
                telemetry=telemetry, auxiliary_reports=auxiliary_reports,
                prewarm_fsdp2_scalar_collectives=settings.train.prewarm_fsdp2_scalar_collectives,
                expect_frozen_engram=settings.model.is_flash_next and settings.model.freeze_ngram_embeddings,
                expect_dedicated_frozen_lookup_group=(
                    settings.model.is_flash_next and settings.model.freeze_ngram_embeddings),
                expect_cpu_shard_optimizer=settings.model.is_flash_next and settings.train.optimizer_cpu_offload,
                expected_cpu_optimizer_bucket_bytes=settings.train.cpu_optimizer_bucket_bytes,
                expected_cpu_optimizer_pageable_master=settings.train.cpu_optimizer_pageable_master,
                expected_cpu_optimizer_overlap_transfers=settings.train.cpu_optimizer_overlap_transfers,
                native_fault_diagnostics=args.native_fault_diagnostics,
                memory_diagnostic=diagnostic is not None,
                checkpoint_keep_last=settings.train.checkpoint_keep_last,
                checkpoint_keep_every=settings.train.checkpoint_keep_every,
                flash_mfu_interval=(int(os.environ.get('QWEN_FLASH_MFU_INTERVAL', '0'))
                                    if settings.model.is_flash_next else 0),
            )
            callbacks = [callback]
            if 'QWEN_FLASH_MFU_WINDOW' in os.environ or 'QWEN_FLASH_MFU_SESSION' in os.environ:
                from megatron.training.callbacks import CallbackManager
                from qwen_sft.megatron.flash_next.mfu_window import (
                    install_window_callbacks, window_from_environment,
                )

                window = window_from_environment(os.environ, callback=callback, out=out,
                                                 settings=settings, resume_iteration=iteration,
                                                 diagnostic_stop_step=(diagnostic.stop_step
                                                                       if diagnostic_mfu is not None else None))
                callbacks = install_window_callbacks(callback, window, CallbackManager)
            replay = nullcontext()
            if settings.train.replay_moe_tail:
                from qwen_sft.megatron.moe_tail import replay_moe_tail

                replay = replay_moe_tail(reuse_size=settings.train.reuse_dispatch_size)
            gdn = nullcontext()
            if settings.train.triton_gdn_output:
                from qwen_sft.megatron.gdn_output import fused_gdn_output

                gdn = fused_gdn_output(
                    strided_gate=settings.train.strided_gdn_gate, fused_layout=settings.train.fused_gdn_layout,
                )
            state = nullcontext()
            if settings.train.reuse_gdn_state:
                from qwen_sft.megatron.gdn_state import reuse_gdn_state

                state = reuse_gdn_state()
            gdn_conv = nullcontext()
            if settings.train.packed_gdn_cuda_conv:
                from qwen_sft.megatron.gdn_conv import packed_gdn_cuda_convolution

                gdn_conv = packed_gdn_cuda_convolution()
            handle = nullcontext()
            if settings.train.reuse_dispatch_handle:
                from qwen_sft.megatron.dispatch_handle import reuse_dispatch_handle

                handle = reuse_dispatch_handle()
            phase_timing = nullcontext()
            if telemetry.enabled and rank == 0:
                from qwen_sft.megatron.telemetry import megatron_phase_timing

                phase_timing = megatron_phase_timing(telemetry.phase)
            ffn_norm = nullcontext()
            if settings.train.recompute_retained_ffn_norm:
                from qwen_sft.megatron.ffn_norm_replay import ffn_norm_replay

                ffn_norm = ffn_norm_replay()
            terminal_cache = nullcontext()
            if settings.train.reuse_terminal_mixer_output:
                from qwen_sft.megatron.terminal_replay import terminal_checkpoint_replay

                terminal_cache = terminal_checkpoint_replay()
            projection_cache = nullcontext()
            if settings.train.gdn_input_replay_positions:
                from qwen_sft.megatron.gdn_input_replay import gdn_input_checkpoint_cache

                projection_cache = gdn_input_checkpoint_cache()
            elif settings.train.cache_mlp_fc2_replay:
                from qwen_sft.megatron.fc2_replay import projection_checkpoint_cache

                projection_cache = projection_checkpoint_cache()
            vision_rope = nullcontext()
            if settings.train.fused_vision_absolute_rope:
                from qwen_sft.megatron.vision_rope import fused_vision_absolute_rope

                vision_rope = fused_vision_absolute_rope()
            language_rope = nullcontext()
            if settings.train.fused_language_absolute_rope:
                from qwen_sft.megatron.language_rope import fused_language_absolute_rope

                language_rope = fused_language_absolute_rope()
            grouped_replay = nullcontext()
            if settings.model.is_dense and (
                settings.train.decoder_retain_mlp_layers or settings.train.decoder_retain_mlp_positions
                or settings.train.decoder_retain_mixer_positions
                or (settings.train.decoder_recompute_layers is not None
                    and settings.train.decoder_recompute_group_size is not None)
            ):
                from qwen_sft.megatron.recompute import qwen35_grouped_replay

                grouped_replay = qwen35_grouped_replay()
            dialogue_optimizer = nullcontext()
            if settings.data.dialogue is not None:
                from qwen_sft.megatron.dialogue_optimizer import dialogue_optimizer_groups

                dialogue_optimizer = dialogue_optimizer_groups(settings.train)
            epoch_checkpoints = nullcontext()
            if cfg.checkpoint.save and len(epoch_boundaries) > 1:
                from qwen_sft.megatron.epoch_checkpoints import epoch_boundary_checkpoints

                # The pinned trainer saves the final state even off interval.
                epoch_checkpoints = epoch_boundary_checkpoints(epoch_boundaries[:-1])
            vision_attention_backend = nullcontext()
            if settings.train.flash_attention_version is not None:
                from qwen_sft.megatron.recipe import inherit_vision_attention_backend

                vision_attention_backend = inherit_vision_attention_backend()
            with ExitStack() as stack:
                for context in (
                    compiler_boundaries, hyper_connections, optimizer_boundaries, host_engram, replay,
                    gdn, state, gdn_conv, handle, phase_timing, grouped_replay, projection_cache, ffn_norm,
                    terminal_cache, vision_rope, language_rope, dialogue_optimizer, epoch_checkpoints,
                    vision_attention_backend,
                ):
                    stack.enter_context(context)
                pretrain(cfg, forward_step, callbacks=callbacks)
            completed = True
        finally:
            try:
                if transfer is not None:
                    print(f"[rank{rank}] Fixed input transfer hits={transfer.hits} uploads={transfer.uploads} bypasses={transfer.bypasses}", flush=True)
                telemetry.close(state="success" if completed else "crashed")
            finally:
                runtime.close()


if __name__ == "__main__":
    main()
