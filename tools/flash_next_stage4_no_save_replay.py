"""CPU research-only six-step replay; deliberately incompatible with checkpoints.

Real records are private: do not log, serialize, or send them to a callback.
This module is not wired to the production provider or launcher and does not
authorize model training. The caller must provide independently trusted input
identities; a caller-supplied archive hash is not a signature or a trust root.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass

import torch
import torch.distributed as dist

from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer


@dataclass(frozen=True)
class _Pending:
    rank: int
    global_id: int
    trace: dict

    def to_record(self):
        raise RuntimeError('research replay forbids trace serialization')


class NoSaveReplayLoader:
    """Consume one consistency-validated metadata plan and never resume.

    ``fetch`` and ``collate`` are isolated injection points for CPU contracts.
    Use ``from_private_sources`` for the actual fixed Action58 fetch/collator.
    """

    def __init__(self, reader, *, rank, dp_size, variant, fetch, collate, close=None, repetitions=1):
        if (type(rank) is not int or type(dp_size) is not int or not 0 <= rank < dp_size
                or variant not in ('A', 'A_prime', 'B', 'C')
                or type(repetitions) is not int or not 1 <= repetitions <= 10):
            raise ValueError('invalid replay geometry')
        self.dp_rank, self.dp_size, self.variant = rank, dp_size, variant
        self.grad_accumulation = {'A': 4, 'A_prime': 4, 'B': 3, 'C': 2}[variant]
        self.physical = 3072 if variant == 'C' else 2048
        self._reader, self._fetch, self._collate, self._close = reader, fetch, collate, close
        self._iteration, self._plan, self._pending = 0, None, []
        self._repetitions, self._cached_plans, self._usage = repetitions, None, Counter()
        self._closed = False
        if repetitions > 1:
            try:
                self._cached_plans = [copy.deepcopy(self._validated_plan(reader.read_step(step), step))
                                      for step in range(10, 16)]
            except Exception:
                try:
                    self.abort()
                except Exception:
                    pass
                raise RuntimeError('private replay repeat setup failed') from None

    @classmethod
    def from_private_sources(cls, *, directory, trace_root, redacted_archive, archive_sha256,
                             rank, variant, base_loader, base_runtime, precompute_mrope=True,
                             repetitions=1):
        """Re-fetch each document from its original DP16 owner and real collator.

        The passed Action58 loader must already be built from the audited fixed
        configuration. Other source, processor and code identities remain the
        caller's responsibility; this factory is not an admission proof.
        """
        from qwen_sft.data.schedule import EpisodeSharder
        from qwen_sft.data.action58 import LoaderRuntime
        from tools.flash_next_stage4_private_replay import PrivateReplayReader
        from tools.flash_next_stage4_real_data_audit import check_occurrence, check_pack

        if (not isinstance(base_runtime, LoaderRuntime) or base_runtime.loader is not base_loader
                or getattr(base_loader.schedule, 'mode', None) != 'fixed' or base_loader.dp_size != 16
                or base_loader.dp_rank != rank or base_loader.physical_workers or base_loader.prefetch_limit
                or base_loader.iteration != 0 or base_loader.pending
                or base_loader._started or base_loader._closed):
            raise ValueError('requires unused synchronous fixed-source DP16 loader')
        runtime_closed = False

        def close_runtime():
            nonlocal runtime_closed
            if runtime_closed:
                return
            runtime_closed = True
            error = False
            # LoaderRuntime.close() stops at the first exception; continue over
            # every owned reader even if loader/decoder teardown fails.
            for owner in (base_loader, *tuple(base_runtime.readers)):
                try:
                    owner.close()
                except Exception:
                    error = True
            if error:
                raise RuntimeError('private runtime cleanup failed') from None

        reader = None
        try:
            reader = PrivateReplayReader(directory, trace_root=trace_root, redacted_archive=redacted_archive,
                                         archive_sha256=archive_sha256, rank=rank, variant=variant)
            sharders = {source: EpisodeSharder(sharder.blocks, seed=base_loader.schedule.seed,
                                               total_streams=16 * base_loader._workers[source])
                        for source, sharder in base_loader._sharders.items()}

            def fetch(occurrence):
                return check_occurrence(occurrence, base_loader, sharders).batch

            def collate(batches, physical):
                return check_pack(batches, physical, precompute_mrope=precompute_mrope)

            return cls(reader, rank=rank, dp_size=16, variant=variant, fetch=fetch,
                       collate=collate, close=close_runtime, repetitions=repetitions)
        except Exception:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass
            try:
                close_runtime()
            except Exception:
                pass
            raise RuntimeError('private replay setup failed') from None

    @property
    def pending(self):
        return tuple(self._pending)

    @property
    def iteration(self):
        return self._iteration

    def start_iteration(self):
        if self._closed or self._iteration != 0 or self._plan is not None or self._pending:
            raise RuntimeError('research start iteration is available only before staging')
        return 0

    def _validated_plan(self, plan, step):
        if (not isinstance(plan, dict) or plan.get('step') != step or plan.get('target_rank') != self.dp_rank
                or plan.get('variant') != self.variant or plan.get('training_authorized') is not False
                or not isinstance(plan.get('packs'), list)
                or len(plan['packs']) != self.grad_accumulation):
            raise ValueError('invalid private replay plan')
        return plan

    def replay_summary(self):
        """Aggregate labels only; never a checkpoint or sample identity."""
        return {'locally_applied_updates': self._iteration, 'declared_repetitions': self._repetitions,
                'local_source_step_usage': {step: self._usage[step] for step in range(10, 16)},
                'scope': 'local counts only; explicit repetition of six data-step plans, not historical replay'}

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise RuntimeError('research replay is closed')
        if self._iteration >= 6 * self._repetitions:
            raise StopIteration
        if len(self._pending) >= self.grad_accumulation:
            raise RuntimeError('research update awaits commit')
        try:
            if self._plan is None:
                source_step = 10 + self._iteration % 6
                plan = (self._reader.read_step(source_step) if self._cached_plans is None
                        else copy.deepcopy(self._cached_plans[source_step - 10]))
                self._validated_plan(plan, source_step)
                self._plan = plan['packs']
            pack = self._plan[len(self._pending)]
            if not isinstance(pack, list) or not pack:
                raise ValueError('empty replay pack')
            batches = tuple(self._fetch(occurrence) for occurrence in pack)
            batch = self._collate(batches, self.physical)
            if not isinstance(batch.input_ids, torch.Tensor) or batch.input_ids.shape != (1, self.physical):
                raise ValueError('invalid collated geometry')
            record = _Pending(self.dp_rank, self._iteration * self.grad_accumulation + len(self._pending),
                              {'sequence_length': batch.lengths.physical,
                               'physical_sequence_length': self.physical,
                               'supervised_tokens': int(batch.loss_mask.sum().item())})
            self._pending.append(record)
            return batch
        except Exception:
            try:
                self.abort()
            except Exception:
                pass
            raise RuntimeError('private replay fetch or collation failed') from None

    def _commit_local(self):
        if self._closed or len(self._pending) != self.grad_accumulation or self._plan is None:
            raise RuntimeError('research update is incomplete')
        self._pending.clear()
        self._plan = None
        self._usage[10 + self._iteration % 6] += 1
        self._iteration += 1

    def commit_update(self, *_args, **_kwargs):
        raise RuntimeError('use the research session coordinated commit')

    def save_state(self):
        raise RuntimeError('research replay cannot checkpoint')

    def restore_state(self, _state):
        raise RuntimeError('research replay cannot restore')

    def _reject_pickle(self, *_args):
        raise RuntimeError('research replay cannot be serialized')

    __getstate__ = __reduce__ = _reject_pickle

    def abort(self):
        if not self._closed:
            self._closed = True
            self._plan = None
            self._cached_plans = None
            self._pending.clear()
            error = False
            try:
                self._reader.close()
            except Exception:
                error = True
            if self._close is not None:
                try:
                    self._close()
                except Exception:
                    error = True
            if error:
                raise RuntimeError('private replay cleanup failed') from None

    close = abort


def _validated_reduction_device(loader, dp_group, reduction_device):
    """Validate the collective device before constructing a research session.

    NCCL is explicitly opt-in and requires the caller to have already selected
    its rank-local CUDA device. A CPU-only check does not validate NCCL itself.
    """
    device = torch.device(reduction_device)
    if not dist.is_initialized():
        if loader.dp_size != 1 or device.type != 'cpu' or device.index is not None:
            raise ValueError('uninitialized research session requires one CPU rank')
        return device
    if (dist.get_world_size(dp_group) != loader.dp_size
            or dist.get_rank(dp_group) != loader.dp_rank):
        raise ValueError('research DP group rank or size mismatch')
    backend = dist.get_backend(dp_group)
    if backend == 'gloo':
        if device.type != 'cpu' or device.index is not None:
            raise ValueError('Gloo research session requires CPU reduction')
    elif backend == 'nccl':
        if (device.type != 'cuda' or device.index is None or not torch.cuda.is_available()
                or device.index != torch.cuda.current_device()):
            raise ValueError('NCCL research session requires explicit current CUDA device')
    else:
        raise ValueError('unsupported research DP backend')
    return device


class NoSaveReplaySession:
    """An isolated UpdateBatchBuffer harness with fail-closed decisions.

    A rank failure after optimizer/model mutation or a local commit cannot be
    rolled back.  Any such failure poisons this no-resume session on surviving
    ranks; no durable distributed transaction or training correctness is claimed.
    """

    def __init__(self, loader, *, dp_group=None, trunk_qsa_layers=12, reduction_device='cpu'):
        device = _validated_reduction_device(loader, dp_group, reduction_device)
        self.loader = loader
        self.buffer = UpdateBatchBuffer(loader, accumulation=loader.grad_accumulation,
                                        dp_group=dp_group, reduction_device=device,
                                        trunk_qsa_layers=trunk_qsa_layers)
        self.dp_group, self._closed = dp_group, False

    def check_no_save_start(self, model_iteration, *, no_save):
        """Minimal isolated callback adapter; never produces checkpoint state."""
        if no_save is not True or self._closed or self.buffer.loader is not self.loader:
            raise RuntimeError('research start requires an explicit no-save session')
        if type(model_iteration) is not int or model_iteration != self.loader.start_iteration():
            raise RuntimeError('model and research replay start iteration differ')
        return model_iteration

    def begin_update(self):
        if self._closed:
            raise RuntimeError('research session is closed')
        try:
            return self.buffer.begin_update()
        except Exception:
            self.abort()
            raise

    def __next__(self):
        if self._closed:
            raise RuntimeError('research session is closed')
        return next(self.buffer)

    def _agree(self, failed):
        vote = torch.tensor([int(failed)], dtype=torch.int64, device=self.buffer.device)
        if dist.is_initialized():
            dist.all_reduce(vote, op=dist.ReduceOp.SUM, group=self.dp_group)
        return int(vote.item()) == 0

    def _reject_pickle(self, *_args):
        raise RuntimeError('research session cannot be serialized')

    __getstate__ = __reduce__ = _reject_pickle

    def commit(self, *, optimizer_succeeded):
        if self._closed:
            raise RuntimeError('research session is closed')
        error = (type(optimizer_succeeded) is not bool or not optimizer_succeeded
                 or self.buffer.global_counts is None
                 or self.buffer.cursor != self.buffer.accumulation
                 or len(self.loader.pending) != self.loader.grad_accumulation)
        try:
            if not self._agree(error):
                raise RuntimeError('research prepare rejected')
            local_error = False
            try:
                self.loader._commit_local()
                self.buffer.finish_update()
            except Exception:
                local_error = True
            if not self._agree(local_error):
                raise RuntimeError('research commit failed; no retry or recovery')
        except Exception:
            self.abort()
            raise RuntimeError('research transaction failed; no retry or recovery') from None

    def abort(self):
        if not self._closed:
            self._closed = True
            try:
                self.loader.abort()
            finally:
                self.buffer.batches, self.buffer.cursor, self.buffer.global_counts = (), 0, None
                self.buffer.start_iteration = None

    close = abort
