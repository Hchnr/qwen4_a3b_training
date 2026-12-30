"""No-save loader for a freshly constructed in-memory research plan.

This module is not wired to the production provider or a trainer. Caller must
bind actual source/recipe/model identities, the private plan, callback and
bounded WORLD16 supervisor before any training. The old offline-only plan and
its flags are not consumed or altered. No sample data is logged or saved.
"""
from dataclasses import replace

import torch

from tools.flash_next_stage4_fresh_plan import (FreshNodePlan, audit_fresh_node,
                                                read_fresh_research_packs,
                                                validate_project_action58_binding)
from tools.flash_next_stage4_no_save_replay import _Pending


def source_settings_for_variant(settings, variant):
    """Derive the same GA4 source recipe from each arm's real train settings."""
    from qwen_sft.config import RunSettings
    if type(settings) is not RunSettings or variant not in ('A', 'A_prime', 'B'):
        raise ValueError('invalid research source settings')
    settings.validate()
    ga = 3 if variant == 'B' else 4
    if settings.train.global_batch_size != 16 * ga or settings.train.micro_batch_size != 1:
        raise ValueError('training batch geometry differs from research variant')
    source = replace(settings, train=replace(settings.train, global_batch_size=64))
    source.validate()
    return source


class FreshNoSaveLoader:
    """Replay one fresh update for at most six updates, refetching each time.

    This protocol is compatible with NoSaveReplaySession, but this class alone
    cannot grant training admission. The loader owns only the base loader;
    caller owns the Action58 LoaderRuntime and must close its readers.
    """
    def __init__(self, plan, *, variant, base_loader, runtime, source_settings,
                 precompute_mrope, max_updates):
        from qwen_sft.data.schedule import EpisodeSharder
        validate_project_action58_binding(base_loader, runtime, source_settings)
        if (type(plan) is not FreshNodePlan or not audit_fresh_node(plan)
                or variant not in ('A', 'A_prime', 'B') or plan.node != base_loader.dp_rank // 8
                or type(precompute_mrope) is not bool
                or precompute_mrope is not source_settings.data.precompute_mrope
                or type(max_updates) is not int or not 1 <= max_updates <= 6
                or base_loader._started or base_loader._closed or base_loader.pending):
            raise ValueError('invalid fresh no-save replay configuration')
        self.dp_rank, self.dp_size, self.variant = base_loader.dp_rank, 16, variant
        self.physical = 2048
        self.grad_accumulation = 3 if variant == 'B' else 4
        self._repetitions = 1  # callback bound is <=6; actual repeated updates limited below
        self._max_updates = max_updates
        self._plan, self._base = plan, base_loader
        self._precompute_mrope = precompute_mrope
        self._sharders = {key: EpisodeSharder(sharder.blocks, seed=base_loader.schedule.seed,
                                               total_streams=16 * base_loader._workers[key])
                          for key, sharder in base_loader._sharders.items()}
        self._iteration, self._pending, self._packs, self._closed = 0, [], None, False

    @property
    def pending(self):
        return tuple(self._pending)

    @property
    def iteration(self):
        return self._iteration

    def start_iteration(self):
        if self._closed or self._iteration or self._pending or self._packs is not None:
            raise RuntimeError('fresh no-save replay has already started')
        return 0

    def __iter__(self):
        return self

    def __next__(self):
        from tools.flash_next_stage4_real_data_audit import check_occurrence, check_pack
        if self._closed:
            raise RuntimeError('fresh no-save replay is closed')
        if self._iteration >= self._max_updates:
            raise StopIteration
        if len(self._pending) >= self.grad_accumulation:
            raise RuntimeError('fresh update awaits commit')
        try:
            if self._packs is None:
                self._packs = read_fresh_research_packs(self._plan, variant=self.variant, rank=self.dp_rank)
            pack = self._packs[len(self._pending)]
            fetched = [check_occurrence({'origin_rank': sample.rank, 'sample': sample.to_record()},
                                        self._base, self._sharders).batch for sample in pack]
            batch = check_pack(fetched, self.physical, precompute_mrope=self._precompute_mrope)
            if not isinstance(batch.input_ids, torch.Tensor) or batch.input_ids.shape != (1, self.physical):
                raise ValueError('fresh replay physical geometry differs')
            slot = self._iteration * self.grad_accumulation + len(self._pending)
            self._pending.append(_Pending(self.dp_rank, slot,
                {'sequence_length': batch.lengths.physical, 'physical_sequence_length': self.physical,
                 'supervised_tokens': int(batch.loss_mask.sum().item())}))
            return batch
        except Exception:
            try:
                self.abort()
            except Exception:
                pass
            raise RuntimeError('fresh private replay fetch or collation failed') from None

    def _commit_local(self):
        if self._closed or len(self._pending) != self.grad_accumulation or self._packs is None:
            raise RuntimeError('fresh private replay update is incomplete')
        self._pending.clear()
        self._packs = None
        self._iteration += 1

    def abort(self):
        if not self._closed:
            self._closed = True
            self._plan = self._packs = None
            self._pending.clear()
            self._base.abort()

    close = abort

    def _reject(self, *_args, **_kwargs):
        raise RuntimeError('fresh private replay cannot be serialized or checkpointed')

    commit_update = save_state = restore_state = state_dict = load_state_dict = _reject
    __getstate__ = __reduce__ = _reject
