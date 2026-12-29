"""Fresh, non-resumable Flash-Next bounded-optimizer memory diagnostic only."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import socket
from unittest.mock import patch

MAX_DIAGNOSTIC_STEPS = 128


@dataclass(frozen=True)
class MemoryDiagnostic:
    output: Path
    init: Path
    proof: Path
    stop_step: int
    local_output: bool = False
    timing: bool = False
    timing_spec: tuple | None = None
    exit_phase_run_id: str | None = None

    @classmethod
    def from_args(cls, args, settings):
        if (not args.no_checkpoint or args.init is None or args.resume is not None
                or args.validate_config or args.stop_after_save is not None
                or type(args.stop_after_step) is not int
                or not 1 <= args.stop_after_step <= MAX_DIAGNOSTIC_STEPS or args.import_proof is None):
            raise ValueError('memory diagnostic requires fresh --init, --import-proof, --no-checkpoint '
                             f'and --stop-after-step 1..{MAX_DIAGNOSTIC_STEPS}; resume and validation are forbidden')
        if (not settings.model.is_flash_next or not settings.model.freeze_ngram_embeddings
                or not settings.parallel.megatron_fsdp or not settings.train.optimizer_cpu_offload
                or settings.train.cpu_optimizer_bucket_bytes is None or settings.train.flash_streaming_dcp):
            raise ValueError('memory diagnostic requires frozen-Engram Flash-Next FSDP CPU bucket mode')
        output = args.out.resolve()
        init = args.init.resolve(strict=True)
        proof = args.import_proof.resolve(strict=True)
        local_output = getattr(args, 'diagnostic_local_output', False)
        if type(local_output) is not bool:
            raise ValueError('diagnostic local output must be boolean')
        if local_output:
            local_rank = int(os.environ['LOCAL_RANK'])
            local_world = int(os.environ['LOCAL_WORLD_SIZE'])
            rank = int(os.environ['RANK'])
            if (not output.is_relative_to(Path('/tmp').resolve()) or local_world < 1
                    or not 0 <= local_rank < local_world or rank % local_world != local_rank):
                raise ValueError('local diagnostic output requires /tmp and consistent local rank')
            creator = local_rank == 0
        else:
            creator = int(os.environ.get('RANK', '0')) == 0
        if not init.is_dir() or not proof.is_file():
            raise ValueError('memory diagnostic requires an existing init directory and proof file')
        # Rank zero creates the output before the remaining ranks necessarily
        # reach this check. It alone owns the atomic new-directory check.
        if ((creator and output.exists())
                or output.is_relative_to(init) or init.is_relative_to(output)):
            raise ValueError('memory diagnostic output must be new and disjoint from init')
        timing = bool(getattr(args, 'memory_diagnostic_timing', False))
        exit_phase_run_id = None
        if getattr(args, 'diagnostic_exit_grace', False):
            exit_phase_run_id = os.environ.get('QWEN_DIAGNOSTIC_EXIT_RUN_ID')
            if not local_output or not isinstance(exit_phase_run_id, str) or not re.fullmatch(r'[0-9a-f]{32}', exit_phase_run_id):
                raise ValueError('exit grace requires node-local diagnostic and a fresh 32-hex run ID')
        timing_spec = None
        if timing:
            if not local_output:
                raise ValueError('diagnostic timing requires node-local diagnostic output')
            from .mfu_window import window_from_environment
            window = window_from_environment(os.environ, callback=None, out=output,
                                             settings=settings, resume_iteration=None)
            if window is None or window.last >= args.stop_after_step:
                raise ValueError('diagnostic timing needs a complete window and a following step before stop')
            timing_spec = (window.first, window.last, window.session)
        return cls(output=output, init=init, proof=proof, stop_step=args.stop_after_step,
                   local_output=local_output, timing=timing, timing_spec=timing_spec,
                   exit_phase_run_id=exit_phase_run_id)

    def validate_runtime(self, config, callbacks):
        settings = config.data.dataset.settings
        forbidden = ('save', 'load', 'ckpt_convert_format', 'ckpt_convert_save',
                     'non_persistent_save_interval', 'save_params_interval', 'save_activations_interval',
                     'save_tokens_per_expert_interval', 'save_wgrads_interval', 'save_dgrads_interval')
        if any(getattr(config.checkpoint, key, None) is not None for key in forbidden):
            raise ValueError('memory diagnostic forbids checkpoint and tensor-dump save settings')
        if (config.train.exit_interval != self.stop_step or not settings.model.is_flash_next
                or not settings.model.freeze_ngram_embeddings or not settings.parallel.megatron_fsdp
                or not settings.train.optimizer_cpu_offload or settings.train.cpu_optimizer_bucket_bytes is None
                or settings.train.flash_streaming_dcp):
            raise ValueError('memory diagnostic runtime differs from its guarded settings')
        if self.timing:
            from megatron.training.callbacks import CallbackManager
            from qwen_sft.megatron.callbacks import ActionTrainCallback
            from .mfu_window import DistributedCoordinatorWindow, WindowCallbacks, install_window_callbacks

            if type(callbacks) is not CallbackManager:
                raise ValueError('diagnostic timing requires the pinned callback manager')
            starts = callbacks.list_callbacks('on_train_step_start')
            if len(starts) != 2:
                raise ValueError('diagnostic timing requires exactly one window and one action callback')
            window = getattr(starts[0], '__self__', None)
            action = getattr(starts[1], '__self__', None)
            if (type(window) is not WindowCallbacks or type(action) is not ActionTrainCallback
                    or window.callback is not action or not window.diagnostic_timing
                    or window.out.resolve() != self.output or window.timer is not None
                    or window.timer_factory is not DistributedCoordinatorWindow
                    or (window.first, window.last, window.session) != self.timing_spec
                    or window.last >= self.stop_step):
                raise ValueError('invalid diagnostic timing callback combination')
            expected = install_window_callbacks(action, window, CallbackManager)
            if any(callbacks.list_callbacks(event) != expected.list_callbacks(event) for event in expected.events):
                raise ValueError('diagnostic callback manager contains unexpected or reordered callbacks')
            callbacks = [action]
        if (len(callbacks) != 1 or not getattr(callbacks[0], 'memory_diagnostic', False)
                or callbacks[0].out.resolve() != self.output):
            raise ValueError('memory diagnostic requires a guarded training callback')


def _no_checkpoint(*_args, **_kwargs):
    raise RuntimeError('memory diagnostic forbids checkpoint and completion publication')


def verify_local_diagnostic_world(models, *, snapshot, init, proof, output):
    """Fail closed if local-output ranks disagree about code, inputs or topology."""
    import torch.distributed as dist

    local = {'error': None}
    try:
        local_rank = int(os.environ['LOCAL_RANK'])
        local_world = int(os.environ['LOCAL_WORLD_SIZE'])
        with Path(proof).open('rb') as stream:
            proof_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        canonical = json.dumps({'snapshot': snapshot, 'init': str(Path(init).resolve(strict=True)),
                                'proof_sha256': proof_sha, 'output': str(Path(output).resolve())},
                               sort_keys=True, separators=(',', ':'))
        local.update(identity=hashlib.sha256(canonical.encode()).hexdigest(),
                     rank=dist.get_rank(), local_rank=local_rank, local_world=local_world,
                     host=socket.gethostname())
    except Exception as exc:
        local['error'] = f'{type(exc).__name__}: {exc}'
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, local)
    if any(not isinstance(x, dict) or x.get('error') for x in reports):
        raise RuntimeError(f'local diagnostic identity preflight failed: {reports}')
    if len({x['identity'] for x in reports}) != 1:
        raise RuntimeError('local diagnostic code, settings, inputs or output differ across WORLD')
    local_world = reports[0]['local_world']
    if (local_world < 1 or len(reports) % local_world or
            any(x['rank'] != i or x['local_world'] != local_world or x['local_rank'] != i % local_world
                for i, x in enumerate(reports))):
        raise RuntimeError('local diagnostic rank geometry differs across WORLD')
    hosts = [reports[i]['host'] for i in range(0, len(reports), local_world)]
    if len(set(hosts)) != len(hosts) or any(
            reports[i]['host'] != hosts[i // local_world] for i in range(len(reports))):
        raise RuntimeError('local diagnostic rank-to-node mapping differs across WORLD')
    return models


@contextmanager
def forbid_checkpoint_publication(training, dcp, callbacks_module):
    """Reject the pinned save entry points even if a caller triggers an unexpected path."""
    with ExitStack() as stack:
        for module, name in ((training, 'save_checkpoint'), (training, 'save_checkpoint_and_time'),
                             (training, 'save_grads'), (training, 'save_activations'),
                             (training, 'save_tokens_per_expert'), (training, 'save_dgrads'),
                             (dcp, 'save'), (dcp, 'save_state_dict'),
                             (callbacks_module, 'publish_completion')):
            stack.enter_context(patch.object(module, name, _no_checkpoint))
        yield
