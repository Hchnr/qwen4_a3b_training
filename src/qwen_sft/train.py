"""Launch the native Megatron Qwen vision-language Action58 training loop."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
from contextlib import nullcontext
from functools import partial
from importlib import metadata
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
        **({"backend": "torch_fsdp2"} if settings.parallel.torch_fsdp2 else {}),
        "gradient_accumulation": settings.gradient_accumulation(settings.ordinary_dp_size(world_size)),
        "megatron_revision": MEGATRON_REVISION, "packages": packages,
        "fla_tilelang": os.environ.get("FLA_TILELANG"),
        "diagnostic_torch_deterministic": os.environ.get("QWEN35_DETERMINISTIC_DIAG") == "1",
        "diagnostic_cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "diagnostic_conv_deterministic": os.environ.get("CAUSAL_CONV1D_DETERMINISTIC"),
        "code_sha256": hashlib.sha256(json.dumps(sources).encode()).hexdigest(),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--init", type=Path, help="Bridge-imported and checked VL weights")
    source.add_argument("--resume", type=Path, help="Resume this run from its latest completed iteration")
    source.add_argument("--validate-config", action="store_true", help="Check the pinned native recipe without CUDA")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--stop-after-save", type=int)
    stop.add_argument("--stop-after-step", type=int)
    parser.add_argument("--no-checkpoint", action="store_true", help="Measure a fresh run without writing checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_run_settings(args.config)
    out = args.out.resolve()
    stop = args.stop_after_save if args.stop_after_save is not None else args.stop_after_step
    if stop is not None and not 1 <= stop <= settings.train.train_iters:
        raise ValueError("Requested stop iteration is outside the fixed training horizon")
    if (args.stop_after_save is not None and args.stop_after_save != settings.train.train_iters
            and args.stop_after_save % settings.train.save_interval):
        raise ValueError("--stop-after-save must select a scheduled save iteration")
    if args.resume and args.resume.resolve(strict=True) != out:
        raise ValueError("Strict resume requires the original path for --out and --resume")
    if args.no_checkpoint and (args.resume or args.stop_after_save is not None):
        raise ValueError("--no-checkpoint cannot be used with --resume or --stop-after-save")
    if args.init and not args.init.is_dir():
        raise FileNotFoundError(args.init)

    if settings.train.torch_fsdp2_copy_engine_all_gather and not args.validate_config:
        from qwen_sft.megatron.copy_engine import configure_copy_engine_process

        configure_copy_engine_process()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parallel = settings.parallel
    minimum_world_size = lcm(parallel.tp * parallel.pp * parallel.cp, parallel.ep * parallel.etp * parallel.pp)
    world_size = minimum_world_size if args.validate_config else int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    parity_directory = os.environ.get("QWEN35_PARITY_DIR")
    if "QWEN35_PAIR_CAPTURE" in os.environ:
        raise ValueError("QWEN35_PAIR_CAPTURE is reserved for internal parity diagnostics")
    isolation = os.environ.get("QWEN35_PAIR_ISOLATION")
    if isolation is not None and (isolation != "1" or not parity_directory or not settings.train.pair_fixed_packs):
        raise ValueError("Document perturbation is restricted to explicitly enabled paired parity diagnostics")
    if parity_directory and not args.validate_config:
        from qwen_sft.megatron.full_model_parity import validate_parity_settings

        validate_parity_settings(settings, world_size=world_size, directory=parity_directory,
                                 init=args.init, resume=args.resume, no_checkpoint=args.no_checkpoint)
        if settings.sft.pack_token_budget == 16128:
            os.environ["QWEN35_PAIR_CAPTURE"] = "1"
        if rank == 0 and os.path.lexists(parity_directory):
            raise FileExistsError(f"full-model parity output already exists: {parity_directory}")
        if rank == 0:
            print("DIAGNOSTIC ONLY: full-shard capture invalidates training performance measurements", flush=True)
    from qwen_sft.megatron.deterministic_diagnostic import configure_deterministic_diagnostic

    deterministic_diag = configure_deterministic_diagnostic(settings)
    if deterministic_diag:
        import torch
        print(f"DIAGNOSTIC rank={rank} torch_deterministic={torch.are_deterministic_algorithms_enabled()} "
              f"CAUSAL_CONV1D_DETERMINISTIC={os.environ.get('CAUSAL_CONV1D_DETERMINISTIC')}", flush=True)
    snapshot = _run_snapshot(settings, world_size)
    checkout = _verify_megatron()
    if not args.validate_config:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Native vision-language training requires CUDA")

    from qwen_sft.megatron.recipe import build_recipe

    if args.validate_config:
        cfg = build_recipe(settings, out)
        if args.no_checkpoint:
            cfg.checkpoint.save = None
        cfg.validate()
        print(json.dumps({
            **snapshot, "megatron_checkout": str(checkout),
            "model_builder": cfg.model.get_builder_cls().__name__,
            "model_config": type(cfg.model).__name__, "native_config": cfg.to_dict(),
        }, indent=2, default=str))
        return

    if args.init is not None and rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    lock = (out / "run.lock").open("a") if rank == 0 else nullcontext()
    with lock as file:
        if file is not None:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        iteration = None
        resume_checkpoint = None
        snapshot_path = out / "run_config.json"
        if args.resume:
            if snapshot != json.loads(snapshot_path.read_text()):
                raise ValueError("Run settings, topology, code or packages differ from the original run")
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
        from qwen_sft.megatron.step import action_vl_forward_step
        from qwen_sft.telemetry import TrainingTelemetry

        cfg = build_recipe(settings, out, init=args.init, resume_checkpoint=resume_checkpoint,
                           resume_iteration=iteration, stop_iteration=stop)
        if args.no_checkpoint:
            cfg.checkpoint.save = None
        runtime = cfg.data.dataset._runtime
        if rank == 0:
            target = out / (f"native_config_resume_{iteration}.json" if iteration else "native_config.json")
            target.write_text(json.dumps(cfg.to_dict(), indent=2, default=str) + "\n")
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
                    settings.model.is_qwen35 and settings.train.precision == "bf16" and settings.train.fp8 is None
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
        if settings.train.host_engram:
            from qwen_sft.megatron.host_engram_training import host_engram_training

            host_engram = host_engram_training(native_fsdp=parallel.megatron_fsdp)
        telemetry = TrainingTelemetry(out, snapshot, model=settings.model, rank=rank)
        transfer = None
        try:
            host_vision_grid = settings.data.host_vision_grid or settings.train.vision_balance
            if settings.data.fixed_device_inputs:
                from qwen_sft.megatron.input_transfer import FixedBatchTransfer

                transfer = FixedBatchTransfer(
                    host_vision_grid=host_vision_grid, slots=settings.data.fixed_device_input_slots,
                )
            loss_reports = []
            pack_capture = None
            if parity_directory and settings.sft.pack_token_budget == 16128:
                from qwen_sft.megatron.paired_pack_capture import PairedPackCapture

                pack_capture = PairedPackCapture(parity_directory, rank, settings.train.train_iters,
                                                 settings.train.pair_fixed_packs,
                                                 perturb=os.environ.get("QWEN35_PAIR_ISOLATION") == "1")
            batch_check = None
            if parallel.tp > 1 and not settings.data.tp_batch_broadcast:
                from qwen_sft.megatron.provider import check_tensor_parallel_batch

                batch_check = partial(check_tensor_parallel_batch, runtime, parallel.tp)
            forward_step = partial(
                action_vl_forward_step, loss_reports=loss_reports, batch_check=batch_check,
                context_parallel_size=parallel.cp,
                supervised_output_tp=parallel.tp if settings.train.supervised_output else None,
                packed_gdn_metadata=settings.train.packed_gdn_metadata,
                host_vision_grid=host_vision_grid, fixed_batch_transfer=transfer,
                masked_head=bool(settings.train.masked_head_chunk_rows),
                pair_fixed_packs=settings.train.pair_fixed_packs,
                pack_capture=pack_capture,
            )
            if settings.train.vision_layer_cudagraphs:
                from qwen_sft.megatron.compile import vision_cudagraph_microbatches

                forward_step = vision_cudagraph_microbatches(forward_step, cfg.model.transformer)
            callback = ActionTrainCallback(
                runtime, out, iteration, loss_reports=loss_reports,
                context_parallel_size=parallel.cp,
                pair_fixed_packs=settings.train.pair_fixed_packs,
                deterministic_diag=deterministic_diag,
                router_metrics_interval=settings.train.router_metrics_interval, text_only=settings.model.text_only,
                telemetry=telemetry,
                prewarm_fsdp2_scalar_collectives=settings.train.prewarm_fsdp2_scalar_collectives,
                parity_directory=parity_directory if not args.validate_config else None,
                parity_steps=settings.train.train_iters,
                pack_capture=pack_capture,
            )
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
            if settings.model.is_qwen35 and (
                settings.train.decoder_retain_mlp_layers or settings.train.decoder_retain_mlp_positions
                or settings.train.decoder_retain_mixer_positions
                or (settings.train.decoder_recompute_layers is not None
                    and settings.train.decoder_recompute_group_size is not None)
            ):
                from qwen_sft.megatron.recompute import qwen35_grouped_replay

                grouped_replay = qwen35_grouped_replay()
            with (
                compiler_boundaries, hyper_connections, optimizer_boundaries, host_engram, replay,
                gdn, state, gdn_conv, handle, phase_timing, grouped_replay, projection_cache, ffn_norm, terminal_cache,
                vision_rope, language_rope,
            ):
                pretrain(cfg, forward_step, callbacks=[callback])
        finally:
            if transfer is not None:
                print(f"[rank{rank}] Fixed input transfer hits={transfer.hits} uploads={transfer.uploads} bypasses={transfer.bypasses}", flush=True)
            telemetry.close()
            runtime.close()


if __name__ == "__main__":
    main()
