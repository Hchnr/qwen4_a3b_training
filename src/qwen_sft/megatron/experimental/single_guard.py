"""Opt-in single FSDP optimizer guard experiment; never wired to a recipe.

All ranks must execute the same stages and correctly configured native process
collectives. A rank death or a failure inside an unfinished child collective
cannot be made recoverable here. Any error poisons the local owner; abandon
all ranks and restart from a complete checkpoint.
"""
import math

import torch.distributed as dist


def make_guarded_single_type(native_single):
    class GuardedSingle(native_single):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._single_poisoned = False
            self._single_phase = 'idle'

        def _poison(self):
            self._single_poisoned = True
            owner = getattr(self, 'optimizer', None)
            if owner is not None and hasattr(owner, 'poisoned'):
                owner.poisoned = True

        def _gather(self, stage, error=None, value=None):
            if not dist.is_initialized():
                self._poison()
                raise RuntimeError('guarded optimizer requires initialized WORLD')
            entries = [None] * dist.get_world_size()
            try:
                dist.all_gather_object(entries, {'stage': stage, 'error': error, 'value': value})
                if any(not isinstance(x, dict) or set(x) != {'stage', 'error', 'value'} for x in entries):
                    raise RuntimeError('incompatible collective payload')
                if any(x['stage'] != stage for x in entries):
                    raise RuntimeError(f'stage mismatch: {entries}')
                if any(x['error'] is not None for x in entries):
                    raise RuntimeError(f'guarded optimizer failed at {stage}: {entries}')
            except BaseException:
                self._poison()
                raise
            return [x['value'] for x in entries]

        def _require(self, phase):
            if self._single_phase != phase:
                self._poison()
                raise RuntimeError(f'guarded optimizer requires phase {phase}')

        def step(self):
            if self._single_poisoned or self._single_phase != 'idle':
                raise RuntimeError('poisoned or reentrant guarded optimizer')
            self._single_phase = 'start'
            try:
                error, desc = None, None
                try:
                    ident = getattr(self, 'chain_guard_identity', None)
                    if not isinstance(ident, str) or not ident:
                        raise ValueError('stable optimizer identity is required')
                    if not getattr(self, 'single_guard_inner_collectives_audited', False):
                        raise ValueError('inner WORLD collective ordering has not been established')
                    if (self.config.clip_grad <= 0 or self.config.dsa_indexer_clip_grad is not None
                            or self.config.grad_norm_skip_threshold != math.inf
                            or self.config.log_num_zeros_in_grad):
                        raise ValueError('unsupported clipping, DSA, skip threshold, or zero counter')
                    desc = (ident, float(self.config.clip_grad))
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                descriptions = self._gather('single-preflight', error, desc)
                if any(item != descriptions[0] for item in descriptions):
                    raise RuntimeError('optimizer identity or configuration differs across ranks')
                return super().step()
            except BaseException:
                self._poison()
                raise
            finally:
                self._single_phase = 'idle'

        def prepare_grads(self):
            self._require('start')
            error, found = None, False
            try: found = bool(super().prepare_grads())
            except Exception as exc: error = f'{type(exc).__name__}: {exc}'
            result = any(self._gather('single-prepare', error, found))
            self._single_phase = 'prepared'
            return result

        def get_grad_norm(self):
            self._require('prepared')
            error, norm, scalar = None, None, None
            try:
                norm = super().get_grad_norm()
                scalar = float(norm)
                if not math.isfinite(scalar): error = 'non-finite overall gradient norm'
            except Exception as exc: error = f'{type(exc).__name__}: {exc}'
            values = self._gather('single-overall-norm', error, scalar)
            if any(value != values[0] for value in values):
                raise RuntimeError('overall gradient norm differs across WORLD ranks')
            self._single_phase = 'norm'
            return norm

        def _compute_grad_norms_by_group(self):
            self._require('norm')
            error, norms, scalars = None, None, None
            try:
                norms = super()._compute_grad_norms_by_group()
                scalars = {k: float(v) for k, v in norms.items()}
                if any(not math.isfinite(v) for v in scalars.values()):
                    error = 'non-finite separate gradient norm'
            except Exception as exc: error = f'{type(exc).__name__}: {exc}'
            values = self._gather('single-separate-norms', error, scalars)
            if any(value != values[0] for value in values):
                raise RuntimeError('separate gradient norms differ across WORLD ranks')
            self._single_phase = 'groups'
            return norms

        def clip_grad_norm(self, clip):
            self._require('prepared')
            error, norm = None, None
            try:
                norm = super().clip_grad_norm(clip)
                if self._single_phase != 'groups':
                    error = 'separate norms were not checked before clipping'
            except Exception as exc: error = f'{type(exc).__name__}: {exc}'
            self._gather('single-clip-complete', error)
            self._single_phase = 'clipped'
            return norm

        def step_with_ready_grads(self):
            self._require('clipped')
            error, result = None, False
            try:
                result = bool(super().step_with_ready_grads())
                if not result: error = 'single optimizer did not complete update'
            except Exception as exc: error = f'{type(exc).__name__}: {exc}'
            self._gather('single-update', error)
            self._single_phase = 'updated'
            return result

        def sharded_state_dict(self, *args, **kwargs):
            if self._single_poisoned or self._single_phase != 'idle':
                raise RuntimeError('poisoned or active optimizer cannot be checkpointed')
            return super().sharded_state_dict(*args, **kwargs)

        def state_dict(self, *args, **kwargs):
            if self._single_poisoned or self._single_phase != 'idle':
                raise RuntimeError('poisoned or active optimizer cannot be checkpointed')
            return super().state_dict(*args, **kwargs)

        def load_state_dict(self, *args, **kwargs):
            if self._single_poisoned or self._single_phase != 'idle':
                raise RuntimeError('poisoned or active optimizer cannot restore')
            return super().load_state_dict(*args, **kwargs)

    return GuardedSingle
