"""Experimental fail-closed chain protocol; not wired into training.

All ranks must enter the same calls in the same order, with matching children
and valid native gradient-stat process groups. This cannot rescue a killed rank,
a broken collective, or a child that fails before another rank completes a
collective inside that child. Any failure after a child update may leave partial
state; poison the chain, abandon the process, and reload a complete checkpoint.
"""
import math

import torch.distributed as dist


def make_guarded_chain_type(native_chain, *, allow_mock_multichild=False):
    """Wrap the pinned chain class without changing or monkeypatching Megatron."""
    class GuardedChain(native_chain):
        def __init__(self, children):
            super().__init__(children)
            self._chain_poisoned = False
            self._chain_authorized = False
            self._guard_phase = 'idle'

        def _clear_authorization(self):
            self._chain_authorized = False
            for child in self.chained_optimizers:
                if hasattr(child, '_finite_norm_verified'):
                    child._finite_norm_verified = False

        def _poison(self):
            self._chain_poisoned = True
            self._clear_authorization()
            for child in self.chained_optimizers:
                owner = getattr(child, 'optimizer', None)
                if owner is not None and hasattr(owner, 'poisoned'):
                    owner.poisoned = True

        def _gather(self, stage, error=None, value=None):
            if not dist.is_initialized():
                raise RuntimeError('guarded chain requires an initialized WORLD group')
            entries = [None] * dist.get_world_size()
            try:
                dist.all_gather_object(entries, {'stage': stage, 'error': error, 'value': value})
            except BaseException:
                self._poison()
                raise
            if any(not isinstance(e, dict) or set(e) != {'stage', 'error', 'value'} for e in entries):
                self._poison()
                raise RuntimeError('guarded chain received an incompatible collective payload')
            if any(e['stage'] != stage for e in entries):
                self._poison()
                raise RuntimeError(f'guarded chain stage mismatch: {entries}')
            if any(e['error'] is not None for e in entries):
                self._poison()
                raise RuntimeError(f'guarded chain failed at {stage}: {entries}')
            return [e['value'] for e in entries]

        def step(self):
            if self._chain_poisoned or self._guard_phase != 'idle':
                raise RuntimeError('poisoned or reentrant optimizer chain')
            self._clear_authorization()
            self._guard_phase = 'start'
            try:
                return super().step()
            except BaseException:
                self._poison()
                raise
            finally:
                self._clear_authorization()
                self._guard_phase = 'idle'

        def _require_phase(self, phase):
            if self._guard_phase != phase:
                self._poison()
                raise RuntimeError(f'guarded chain requires phase {phase}')

        def prepare_grads(self):
            self._require_phase('start')
            invalid = None
            description = None
            try:
                children = [(f'{type(c).__module__}.{type(c).__qualname__}',
                             getattr(c, 'chain_guard_identity', None)) for c in self.chained_optimizers]
                if (not children or any(not isinstance(c[1], str) or not c[1] for c in children)
                        or len({c[1] for c in children}) != len(children)):
                    raise ValueError('children require unique stable identities')
                if len(children) > 1 and (
                    not allow_mock_multichild or str(dist.get_backend()) != 'gloo'
                    or not all(getattr(c, 'chain_guard_cpu_mock', False) for c in self.chained_optimizers)
                ):
                    raise ValueError('multiple children are disabled except explicit Gloo test doubles')
                if (self.config.clip_grad <= 0 or self.config.dsa_indexer_clip_grad is not None
                        or self.config.grad_norm_skip_threshold != math.inf
                        or self.config.log_num_zeros_in_grad):
                    raise ValueError('unsupported clipping, DSA, skip threshold, or zero counter')
                if (self.config.overlap_param_gather_with_optimizer_step
                        or self.config.reuse_grad_buf_for_mxfp8_param_ag):
                    raise ValueError('overlapped or deferred parameter sync is unsupported')
                description = (children, float(self.config.clip_grad))
            except Exception as exc:
                invalid = f'{type(exc).__name__}: {exc}'
            descriptions = self._gather('preflight', invalid, description)
            if any(item != descriptions[0] for item in descriptions):
                self._poison()
                raise RuntimeError('child type or order differs across ranks')
            error, found = None, False
            try:
                found = bool(super().prepare_grads())
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            result = any(self._gather('prepare', error, found))
            self._guard_phase = 'prepared'
            return result

        def get_grad_norm(self):
            self._require_phase('prepared')
            error, norm, scalar = None, None, None
            try:
                norm = super().get_grad_norm()
                scalar = float(norm)
                if not math.isfinite(scalar):
                    error = 'non-finite overall gradient norm'
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            values = self._gather('overall-norm', error, scalar)
            if any(value != values[0] for value in values):
                raise RuntimeError('overall gradient norm differs across WORLD ranks')
            self._guard_phase = 'norm'
            return norm

        def _compute_grad_norms_by_group(self):
            self._require_phase('norm')
            error, norms, scalars = None, None, None
            try:
                norms = super()._compute_grad_norms_by_group()
                scalars = {k: float(v) for k, v in norms.items()}
                if any(not math.isfinite(value) for value in scalars.values()):
                    error = 'non-finite separate gradient norm'
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            values = self._gather('separate-norms', error, scalars)
            if any(value != values[0] for value in values):
                raise RuntimeError('separate gradient norms differ across WORLD ranks')
            self._guard_phase = 'groups'
            self._chain_authorized = True
            for child in self.chained_optimizers:
                if hasattr(child, '_finite_norm_verified'):
                    child._finite_norm_verified = True
            return norms

        def step_with_ready_grads(self):
            self._require_phase('groups')
            self._gather('authorization', None if self._chain_authorized else 'not authorized')
            try:
                for index, child in enumerate(self.chained_optimizers):
                    error = None
                    try:
                        if not child.step_with_ready_grads():
                            error = 'child did not complete update'
                    except Exception as exc:
                        error = f'{type(exc).__name__}: {exc}'
                    self._gather(f'child-{index}', error)
            finally:
                self._clear_authorization()
            return True

        def sharded_state_dict(self, *args, **kwargs):
            if self._chain_poisoned or self._guard_phase != 'idle':
                raise RuntimeError('poisoned or active optimizer chain cannot be checkpointed')
            return super().sharded_state_dict(*args, **kwargs)

        def state_dict(self, *args, **kwargs):
            if self._chain_poisoned or self._guard_phase != 'idle':
                raise RuntimeError('poisoned or active optimizer chain cannot be checkpointed')
            return super().state_dict(*args, **kwargs)

        def load_state_dict(self, *args, **kwargs):
            if self._chain_poisoned or self._guard_phase != 'idle':
                raise RuntimeError('poisoned or active optimizer chain cannot restore')
            return super().load_state_dict(*args, **kwargs)

    return GuardedChain
