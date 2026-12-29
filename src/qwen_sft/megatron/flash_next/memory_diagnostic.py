"""Fresh, non-resumable Flash-Next bounded-optimizer memory diagnostic only."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from unittest.mock import patch


@dataclass(frozen=True)
class MemoryDiagnostic:
    output: Path
    init: Path
    proof: Path
    stop_step: int

    @classmethod
    def from_args(cls, args, settings):
        if (not args.no_checkpoint or args.init is None or args.resume is not None
                or args.validate_config or args.stop_after_save is not None
                or args.stop_after_step not in (1, 2) or args.import_proof is None):
            raise ValueError('memory diagnostic requires fresh --init, --import-proof, --no-checkpoint '
                             'and --stop-after-step 1 or 2; resume and validation are forbidden')
        if (not settings.model.is_flash_next or not settings.model.freeze_ngram_embeddings
                or not settings.parallel.megatron_fsdp or not settings.train.optimizer_cpu_offload
                or settings.train.cpu_optimizer_bucket_bytes is None):
            raise ValueError('memory diagnostic requires frozen-Engram Flash-Next FSDP CPU bucket mode')
        output = args.out.resolve()
        init = args.init.resolve(strict=True)
        proof = args.import_proof.resolve(strict=True)
        if not init.is_dir() or not proof.is_file():
            raise ValueError('memory diagnostic requires an existing init directory and proof file')
        # Rank zero creates the output before the remaining ranks necessarily
        # reach this check. It alone owns the atomic new-directory check.
        if ((int(os.environ.get('RANK', '0')) == 0 and output.exists())
                or output.is_relative_to(init) or init.is_relative_to(output)):
            raise ValueError('memory diagnostic output must be new and disjoint from init')
        return cls(output=output, init=init, proof=proof, stop_step=args.stop_after_step)

    def validate_runtime(self, config, callbacks):
        settings = config.data.dataset.settings
        forbidden = ('save', 'load', 'ckpt_convert_format', 'ckpt_convert_save',
                     'non_persistent_save_interval', 'save_params_interval', 'save_activations_interval',
                     'save_tokens_per_expert_interval', 'save_wgrads_interval', 'save_dgrads_interval')
        if any(getattr(config.checkpoint, key, None) is not None for key in forbidden):
            raise ValueError('memory diagnostic forbids checkpoint and tensor-dump save settings')
        if (config.train.exit_interval != self.stop_step or not settings.model.is_flash_next
                or not settings.model.freeze_ngram_embeddings or not settings.parallel.megatron_fsdp
                or not settings.train.optimizer_cpu_offload or settings.train.cpu_optimizer_bucket_bytes is None):
            raise ValueError('memory diagnostic runtime differs from its guarded settings')
        if (len(callbacks) != 1 or not getattr(callbacks[0], 'memory_diagnostic', False)
                or callbacks[0].out.resolve() != self.output):
            raise ValueError('memory diagnostic requires a guarded training callback')


def _no_checkpoint(*_args, **_kwargs):
    raise RuntimeError('memory diagnostic forbids checkpoint and completion publication')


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
