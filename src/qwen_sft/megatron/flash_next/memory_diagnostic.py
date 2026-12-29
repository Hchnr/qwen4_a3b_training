"""Fresh, non-resumable Flash-Next bounded-optimizer memory diagnostic only."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import socket
from unittest.mock import patch

MAX_DIAGNOSTIC_STEPS = 128
_ACTIVE_DIAGNOSTIC = ContextVar('flash_next_active_memory_diagnostic', default=None)


@dataclass(frozen=True)
class MemoryDiagnostic:
    output: Path
    init: Path
    proof: Path
    stop_step: int
    local_output: bool = False
    expert_placement: Path | None = None
    expert_placement_sha256: str | None = None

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
        placement = getattr(args, 'diagnostic_expert_placement', None)
        placement_sha = getattr(args, 'diagnostic_expert_placement_sha256', None)
        if (placement is None) != (placement_sha is None):
            raise ValueError('expert placement requires its explicit SHA256')
        if placement is not None:
            if not local_output:
                raise ValueError('expert placement requires node-local diagnostic output')
            from .expert_diagnostic import read_placement

            placement = Path(placement).resolve(strict=True)
            read_placement(placement, placement_sha)
        return cls(output=output, init=init, proof=proof, stop_step=args.stop_after_step, local_output=local_output,
                   expert_placement=placement, expert_placement_sha256=placement_sha)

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
        if self.expert_placement is not None:
            _check_configured_expert_placement(config, self)
        if isinstance(callbacks, list):
            if (len(callbacks) != 1 or not getattr(callbacks[0], 'memory_diagnostic', False)
                    or callbacks[0].out.resolve() != self.output):
                raise ValueError('memory diagnostic requires a guarded training callback')
        else:
            from megatron.training.callbacks import CallbackManager
            from .mfu_window import validate_diagnostic_window_callbacks

            if not self.local_output:
                raise ValueError('diagnostic MFU requires node-local output')
            validate_diagnostic_window_callbacks(callbacks, output=self.output, stop_step=self.stop_step,
                                                 manager_type=CallbackManager)


def _placement_hook(config):
    from .pre_wrap import prepare_flash_next_fsdp_model

    matches = [(i, hook) for i, hook in enumerate(config.model.pre_wrap_hooks)
               if isinstance(hook, partial) and hook.func is prepare_flash_next_fsdp_model]
    if len(matches) != 1:
        raise ValueError('expert placement requires exactly one guarded Flash-Next pre-wrap hook')
    return matches[0]


def _check_configured_expert_placement(config, diagnostic):
    _index, hook = _placement_hook(config)
    expected = (diagnostic.expert_placement, diagnostic.expert_placement_sha256)
    init, proof = hook.keywords.get('init'), hook.keywords.get('verified_import_proof')
    if (not diagnostic.local_output or config.checkpoint.save is not None or config.checkpoint.load is not None
            or hook.keywords.get('expert_placement') != expected
            or init is None or Path(init).resolve() != diagnostic.init
            or not hook.keywords.get('require_verified_import')
            or proof is None or Path(proof).resolve() != diagnostic.proof):
        raise ValueError('expert placement requires matching verified fresh no-checkpoint diagnostic')


def configure_expert_placement(config, diagnostic):
    if (not isinstance(diagnostic, MemoryDiagnostic) or diagnostic.expert_placement is None
            or diagnostic.expert_placement_sha256 is None or not diagnostic.local_output
            or config.checkpoint.save is not None or config.checkpoint.load is not None):
        raise ValueError('expert placement is restricted to a fresh node-local no-checkpoint diagnostic')
    index, hook = _placement_hook(config)
    if 'expert_placement' in hook.keywords:
        raise ValueError('expert placement pre-wrap hook is already configured')
    config.model.pre_wrap_hooks[index] = partial(hook.func, *hook.args,
        **{**hook.keywords, 'expert_placement': (diagnostic.expert_placement, diagnostic.expert_placement_sha256)})
    _check_configured_expert_placement(config, diagnostic)


def require_active_expert_placement(expert_placement):
    diagnostic = _ACTIVE_DIAGNOSTIC.get()
    if (not isinstance(diagnostic, MemoryDiagnostic) or not diagnostic.local_output
            or diagnostic.expert_placement is None
            or expert_placement != (diagnostic.expert_placement, diagnostic.expert_placement_sha256)):
        raise ValueError('expert placement requires the active guarded no-checkpoint diagnostic')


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
def forbid_checkpoint_publication(training, dcp, callbacks_module, *, diagnostic=None):
    """Reject the pinned save entry points even if a caller triggers an unexpected path."""
    with ExitStack() as stack:
        for module, name in ((training, 'save_checkpoint'), (training, 'save_checkpoint_and_time'),
                             (training, 'save_grads'), (training, 'save_activations'),
                             (training, 'save_tokens_per_expert'), (training, 'save_dgrads'),
                             (dcp, 'save'), (dcp, 'save_state_dict'),
                             (callbacks_module, 'publish_completion')):
            stack.enter_context(patch.object(module, name, _no_checkpoint))
        token = _ACTIVE_DIAGNOSTIC.set(diagnostic)
        try:
            yield
        finally:
            _ACTIVE_DIAGNOSTIC.reset(token)
