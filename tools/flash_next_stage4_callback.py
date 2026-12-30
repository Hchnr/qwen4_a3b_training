"""Opt-in, no-save callback bridge for isolated A/A-prime/GA3 replay research.

This module is not wired to the trainer or launcher.  The guarded scope below
is a necessary part of a future diagnostic, not an admission/proof or a claim
of complete checkpoint interception.  Error votes do not roll back model or
optimizer mutations, and hard rank failure still relies on the bounded
process group and external supervisor.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic, forbid_checkpoint_publication
from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
from tools.flash_next_stage4_mfu_geometry import capture_pending_geometry, commit_audited_update
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession

_TESTED_NATIVE_CALLBACK_SHA256 = '3cab9bd6e68fd26113fa665e43e5da8b91e6cdec2df97b1120af358c49089c17'


def _validate_native_callback_binding(callback, callbacks_module):
    """Reject callback source drift and per-instance method replacements."""
    path = Path(callbacks_module.__file__).resolve(strict=True)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != _TESTED_NATIVE_CALLBACK_SHA256:
        raise ValueError('native callback source differs from the research binding')
    for name in ('on_train_start', 'on_train_step_start', 'on_train_step_end', 'on_train_end',
                 'on_checkpoint_saved', '_router_record', '_count_routes'):
        bound = getattr(callback, name, None)
        expected = getattr(type(callback), name, None)
        if not callable(expected) or getattr(bound, '__func__', None) is not expected:
            raise ValueError('native callback method differs from the research binding')


class _ResearchBridge:
    def __init__(self, session, callback, callback_module):
        if not isinstance(session, NoSaveReplaySession):
            raise TypeError('expected a research replay session')
        self.session, self.callback, self.callback_module = session, callback, callback_module
        self.active = True
        self._clock_iteration = None
        self._clock_start_ns = None
        self._clock_committed = False
        self._clock_finished = False
        self._clock_records = []
        self._clock_overheads = []
        self._enforce_cuda_synchronize = False
        self._now_ns = time.monotonic_ns

    def _abort(self):
        try:
            self.session.abort()
        except Exception:
            pass

    def _vote(self, operation):
        """Local-only operation, then one coordinated success decision."""
        result, failed = None, False
        try:
            if not self.active or self.session._closed:
                raise RuntimeError('inactive research scope')
            result = operation()
        except Exception:
            failed = True
        try:
            accepted = self.session._agree(failed)
        except Exception:
            self._abort()
            raise RuntimeError('research peer decision failed; no retry or recovery') from None
        if failed or not accepted:
            self._abort()
            raise RuntimeError('research callback check failed; no retry or recovery') from None
        return result

    def _identity(self, callback):
        if (callback is not self.callback or callback.runtime.loader is not self.session.loader
                or callback.runtime.update_buffer is not self.session.buffer
                or getattr(callback, '_no_save_research_bridge', None) is not self):
            raise RuntimeError('research callback identity changed')

    def start(self, callback, context):
        def local():
            self._identity(callback)
            if callback.resume_iteration is not None:
                raise RuntimeError('research resume is forbidden')
            return self.session.check_no_save_start(context.train_state.iteration, no_save=True)
        return self._vote(local)

    def _timing_boundary(self, callback, *, next_iteration, at_end, completed_iteration=None):
        """Measure one local entry-to-entry interval and WORLD maximum.

        All differences use each rank's own monotonic clock, never compare
        clocks across nodes.  Extra clock decisions/reductions occur after the
        timestamp and are therefore part of the next interval.  The final
        timing-file publication is after the last timestamp and excluded.
        """
        entered = self._now_ns()
        vote_started = self._now_ns()

        def validate_local():
            self._identity(callback)
            if (self._clock_finished or type(next_iteration) is not int or next_iteration < 1
                    or type(entered) is not int or entered <= 0):
                raise RuntimeError('invalid research timing boundary')
            if self._enforce_cuda_synchronize and self._now_ns is not time.monotonic_ns:
                raise RuntimeError('research scope requires the native monotonic clock')
            if at_end and (type(completed_iteration) is not int
                           or completed_iteration != self.session.loader.iteration):
                raise RuntimeError('trainer and replay disagree at the final timing boundary')
            if self._clock_iteration is None:
                if at_end or next_iteration != 1:
                    raise RuntimeError('research clock requires a fresh first update')
                return (0, 0)
            if (not self._clock_committed or next_iteration != self._clock_iteration + 1
                    or entered <= self._clock_start_ns):
                raise RuntimeError('unfinished or out-of-order research timing interval')
            return (entered - self._clock_start_ns, 1)

        local_elapsed, has_previous = self._vote(validate_local)
        vote_finished = self._now_ns()
        reduce_started = self._now_ns()
        try:
            vector = torch.tensor([local_elapsed, next_iteration, -next_iteration,
                                   has_previous, -has_previous, int(at_end), -int(at_end)],
                                  dtype=torch.int64, device=self.session.buffer.device)
            if dist.is_initialized():
                dist.all_reduce(vector, op=dist.ReduceOp.MAX, group=self.session.dp_group)
            values = vector.cpu().tolist()
            maximum, max_iteration, minus_min_iteration, max_previous, minus_min_previous, max_end, minus_min_end = values
            if (max_iteration != next_iteration or minus_min_iteration != -next_iteration
                    or max_previous != has_previous or minus_min_previous != -has_previous
                    or max_end != int(at_end) or minus_min_end != -int(at_end)
                    or (has_previous and (maximum < local_elapsed or local_elapsed <= 0))):
                raise RuntimeError('research timing ranks disagree')
        except Exception:
            self._abort()
            raise RuntimeError('research timing reduction failed; no retry or recovery') from None
        reduce_finished = self._now_ns()
        record = None
        if has_previous:
            record = {'iteration': self._clock_iteration,
                      'start_monotonic_ns': self._clock_start_ns,
                      'end_monotonic_ns': entered,
                      'local_elapsed_ns': local_elapsed,
                      'world_max_local_elapsed_ns': maximum,
                      'end_boundary': 'train_end_entry' if at_end else 'next_step_entry'}
            self._clock_records.append(record)
        overhead = {'boundary': 'train_end_entry' if at_end else 'step_entry',
                    'next_iteration': next_iteration,
                    'validation_vote_local_ns': vote_finished - vote_started,
                    'max_reduce_local_ns': reduce_finished - reduce_started}
        self._clock_overheads.append(overhead)
        if record is not None:
            def persist_completed_interval():
                rank = dist.get_rank() if dist.is_initialized() else 0
                directory = callback.out / 'research_step_wallclock' / f'iter_{record["iteration"]:07d}'
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f'rank_{rank:05d}.json'
                payload = {
                    'status': 'INCOMPLETE', 'rank': rank, 'world_size': self.session.loader.dp_size,
                    'record': record,
                    'boundary_overhead_excluding_this_write': dict(overhead),
                    'gpu_completion': {'cuda_synchronize_required': self._enforce_cuda_synchronize,
                                       'independent_async_work_verified': False},
                    'identity_binding': 'caller runner must bind source, recipe, data and attempt',
                    'excluded_from_this_interval': ('this interval-record write and its vote; those occur '
                                                    'in the next interval unless this is the final boundary'),
                }
                with path.open('x', encoding='utf-8') as stream:
                    json.dump(payload, stream, indent=2, allow_nan=False)
                    stream.write('\n')
                    stream.flush()
                    os.fsync(stream.fileno())
            persist_started = self._now_ns()
            self._vote(persist_completed_interval)
            overhead['step_record_write_and_vote_local_ns'] = self._now_ns() - persist_started
        if at_end:
            self._clock_finished = True
        else:
            self._clock_iteration, self._clock_start_ns = next_iteration, entered
            self._clock_committed = False

    def begin_step(self, callback, context):
        # This is reached at the native step-start callback before staging or
        # any of this bridge's diagnostics and additional synchronization.
        self._timing_boundary(callback, next_iteration=context.train_state.iteration + 1, at_end=False)
        def local():
            self._identity(callback)
            if (not isinstance(callback._flash_mfu_audit, FlashRuntimeAudit)
                    or callback._cpu_optimizer_audit is None
                    or context.train_state.iteration != self.session.loader.iteration):
                raise RuntimeError('research step start is not ready')
            if (self._enforce_cuda_synchronize and
                    (not torch.cuda.is_available() or callback._flash_mfu_audit._sync is not torch.cuda.synchronize)):
                raise RuntimeError('research timing requires the real CUDA synchronize function')
            callback._flash_mfu_audit.begin(context.train_state.iteration + 1)
            callback.learning_rate = max(float(g['lr']) for g in context.optimizer.param_groups)
            callback._cpu_optimizer_audit.before_step()
            callback.vision_forwards = 0
            if callback._engram is not None:
                callback._engram.reset()
            callback.loss_reports.clear()
            callback.auxiliary_reports.clear()
            callback._observe_routers = True
            callback._router_counts = {layer: [] for layer in callback._router_topk}
        self._vote(local)
        try:
            return self.session.begin_update()
        except Exception:
            self._abort()
            raise RuntimeError('research update staging failed; no retry or recovery') from None

    def _validate_local_end(self, callback, context):
        """Apply the native callback's loss/vision/probe checks without collectives."""
        self._identity(callback)
        loader, buffer = self.session.loader, self.session.buffer
        if (context.skipped_iter or not context.loss_dict or 'lm loss' not in context.loss_dict
                or context.train_state.iteration != loader.iteration):
            raise RuntimeError('optimizer update did not complete')
        loss = float(context.loss_dict['lm loss'].item())
        grad_norm = float(context.grad_norm) if context.grad_norm is not None else None
        if not math.isfinite(loss) or (grad_norm is not None and not math.isfinite(grad_norm)):
            raise RuntimeError('non-finite training result')
        if (buffer.loader is not loader or buffer.global_counts is None
                or buffer.cursor != buffer.accumulation):
            raise RuntimeError('incomplete staged update')
        iteration = loader.iteration + 1
        audit = callback._cpu_optimizer_audit.after_step()
        audit.update(iteration=iteration, rank=dist.get_rank())
        directory = callback.out / 'cpu_optimizer_audit' / f'iter_{iteration:07d}'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'rank_{dist.get_rank():05d}_{time.time_ns()}.json'
        with path.open('x') as stream:
            json.dump(audit, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())

        observations = {}
        for group, (name, parameter, previous) in callback.param_probes.items():
            current = self.callback_module._sample_tensor(parameter)
            grad = getattr(parameter, 'main_grad', parameter.grad) if parameter.requires_grad else None
            grad_sample = self.callback_module._sample_tensor(grad) if grad is not None else None
            observations[group] = {
                'name': name, 'changed_values': int(torch.count_nonzero(current != previous)),
                'sampled_values': current.numel(),
                'sample_sha256': hashlib.sha256(current.numpy().tobytes()).hexdigest(),
                'grad_max_abs': float(grad_sample.abs().max()) if grad_sample is not None and grad_sample.numel() else None,
            }
            callback.param_probes[group] = (name, parameter, current)
        if callback._engram is not None:
            observations['engram'] = callback._engram.result()
        if observations.get('frozen_vision', {}).get('changed_values', 0):
            raise RuntimeError('frozen vision parameters changed')
        if callback.param_probes and callback.vision_forwards != loader.grad_accumulation:
            raise RuntimeError('vision forward count differs from delivered microbatches')

        if (len(callback.loss_reports) != len(loader.pending)
                or len(callback.auxiliary_reports) != len(loader.pending)
                or len(buffer.batches) != len(loader.pending)):
            raise RuntimeError('loss reports differ from staged microbatches')
        values = torch.stack(callback.loss_reports).cpu().tolist()
        local_loss = []
        for record, batch, auxiliary, (loss_sum, tokens) in zip(
                loader.pending, buffer.batches, callback.auxiliary_reports, values, strict=True):
            if int(tokens) != record.trace['supervised_tokens'] or not math.isfinite(loss_sum):
                raise RuntimeError('native loss differs from the supervised batch')
            counts = batch_loss_counts(batch)
            mtp_tokens, queries = auxiliary['mtp_tokens'], tuple(auxiliary['qsa_queries'])
            sums = (auxiliary['mtp_sum'], *auxiliary['qsa_sums'])
            if (counts.ce != record.trace['supervised_tokens'] or type(mtp_tokens) is not int
                    or any(type(count) is not int for count in queries)
                    or mtp_tokens != counts.mtp or queries != counts.qsa
                    or len(sums) != len(counts.qsa) + 1
                    or any(not isinstance(value, torch.Tensor) or value.numel() != 1 for value in sums)):
                raise RuntimeError('invalid auxiliary loss geometry')
            parts = torch.stack([value.detach().float().reshape(()) for value in sums]).cpu().tolist()
            if not all(math.isfinite(value) for value in parts):
                raise RuntimeError('non-finite auxiliary loss')
            local_loss.append({'local_loss_sum': loss_sum, 'local_loss_tokens': int(tokens),
                               'mtp_loss_sum': parts[0], 'mtp_loss_tokens': mtp_tokens,
                               'qsa_loss_sums': parts[1:], 'qsa_loss_queries': list(queries)})
        records = capture_pending_geometry(self.session)
        from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader
        staging = loader.staging_metrics() if isinstance(loader, ThreeKNoSaveLoader) else None
        return iteration, loss, grad_norm, observations, local_loss, records, staging

    def end_step(self, callback, context):
        # Every rank votes before a router or commit collective, including if
        # CUDA synchronization, loss validation or local audit fails.
        def end_sample():
            if (not callback._flash_mfu_audit.active
                    or (self._enforce_cuda_synchronize and
                        (not torch.cuda.is_available()
                         or callback._flash_mfu_audit._sync is not torch.cuda.synchronize))):
                raise RuntimeError('every research step requires a synchronized runtime sample')
            callback._flash_mfu_audit.end()
            if callback._flash_mfu_audit.elapsed is None:
                raise RuntimeError('runtime synchronization did not complete')
        self._vote(end_sample)
        iteration, loss, grad_norm, observations, local_loss, records, staging = self._vote(
            lambda: self._validate_local_end(callback, context))
        def validate_router():
            if not callback._observe_routers:
                raise RuntimeError('router observation is required')
            record = callback._router_record(self.session.loader, iteration)
            names = [*(f'trunk.{i}' for i in range(48)), 'mtp.0']
            layers = record['layers']
            ga = self.session.loader.grad_accumulation
            if (record['iteration'] != iteration or record['rank'] != self.session.loader.dp_rank
                    or record['microbatches'] != ga or record['first_global_slot'] != (iteration - 1) * ga
                    or [entry['layer'] for entry in layers] != names):
                raise RuntimeError('research router identities differ from the required model')
            for entry in layers:
                counts = entry['expert_counts']
                numeric_fields = ('topk', 'tokens', 'actual_assignments', 'expected_assignments',
                                  'omitted_assignments', 'invalid_token_rows', 'useful_tokens', 'useful_assignments')
                if (any(type(entry[name]) is not int or entry[name] < 0 for name in numeric_fields)
                        or entry['topk'] != 10 or not isinstance(counts, list) or len(counts) != 512
                        or any(type(value) is not int or value < 0 for value in counts)
                        or entry['tokens'] != ga * self.session.loader.physical or entry['useful_tokens'] > entry['tokens']
                        or entry['actual_assignments'] != entry['tokens'] * 10
                        or entry['expected_assignments'] != entry['actual_assignments']
                        or entry['omitted_assignments'] != 0 or sum(counts) != entry['actual_assignments']
                        or entry['invalid_token_rows'] != 0
                        or entry['useful_assignments'] != entry['useful_tokens'] * 10):
                    raise RuntimeError('research router is not full Top-10/512')
            return record
        router = self._vote(validate_router)
        callback._observe_routers = False
        callback._router_counts.clear()
        try:
            commit_audited_update(self.session, callback._flash_mfu_audit,
                                  optimizer_succeeded=True, router_record=router)
        except Exception:
            self._abort()
            raise RuntimeError('research commit failed; no retry or recovery') from None

        def publish_local_geometry():
            with callback.trace.open('a') as stream:
                for record, report in zip(records, local_loss, strict=True):
                    metadata = record.to_record()
                    metadata.update(report)
                    metadata.update(rank=self.session.loader.dp_rank, iteration=iteration, lr=callback.learning_rate, loss=loss,
                                    optimizer_step=iteration, grad_norm=grad_norm,
                                    vision_forwards=callback.vision_forwards, parameter_probes=observations,
                                    cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                                    cuda_peak_reserved=torch.cuda.max_memory_reserved(),
                                    flash_mfu={'status': 'INCOMPLETE', 'reason': 'research runtime geometry incomplete'})
                    stream.write(json.dumps(metadata, allow_nan=False) + '\n')
            with callback.router_trace.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(router, allow_nan=False) + '\n')
            if staging is not None:
                directory = callback.out / 'research_staging_cost'
                directory.mkdir(parents=True, exist_ok=True)
                staging.update(rank=self.session.loader.dp_rank,
                    cache_semantics='membership immediately before fetch; not a provider hit counter',
                    io_semantics='process-wide /proc/self/io read_bytes delta during staging')
                with (directory / f'rank_{self.session.loader.dp_rank:05d}.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(staging, allow_nan=False) + '\n')
        self._vote(publish_local_geometry)
        if self._clock_iteration != iteration or self._clock_committed:
            self._abort()
            raise RuntimeError('research timing commit does not match update')
        self._clock_committed = True

    def finish_training(self, callback, context):
        """Close the last completed update before end-of-run audit/cleanup."""
        next_iteration = self.session.loader.iteration + 1
        self._timing_boundary(callback, next_iteration=next_iteration, at_end=True,
                              completed_iteration=context.train_state.iteration)

        def publish_timing():
            rank = dist.get_rank() if dist.is_initialized() else 0
            directory = callback.out / 'research_step_wallclock'
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f'rank_{rank:05d}.json'
            if ([item['iteration'] for item in self._clock_records]
                    != list(range(1, self.session.loader.iteration + 1))
                    or len(self._clock_overheads) != len(self._clock_records) + 1):
                raise RuntimeError('research timing coverage is incomplete')
            payload = {
                'status': 'INCOMPLETE', 'rank': rank, 'world_size': self.session.loader.dp_size,
                'definition': ('local monotonic research-bridge entry immediately after native step-start '
                               'delegation and before staging, to next bridge entry; final update ends '
                               'at research-bridge entry immediately after native train-end delegation'),
                'gpu_completion': {'cuda_synchronize_required': self._enforce_cuda_synchronize,
                                   'evidence': ('each update passed FlashRuntimeAudit.end and subsequent '
                                                'WORLD votes before commit was marked; CUDA synchronize '
                                                'was required by scope only when cuda_synchronize_required '
                                                'is true; independent asynchronous-work verification remains')},
                'world_aggregation': ('maximum of local elapsed intervals, not a cross-node unified clock '
                                      'or a globally synchronized start/end window'),
                'included': ['data staging', 'forward/backward', 'optimizer', 'step-end checks',
                             'WORLD votes', 'replay commit', 'runtime audit and trace writes'],
                'excluded': ['final timing-file publication and its vote', 'publication-receipt write and its vote',
                             'end-of-run frozen audit/cleanup',
                             'checkpoint save/recovery'],
                'instrumentation': ('validation-vote and MAX-reduction durations are per-rank host wall '
                                    'time at the indicated boundary; beginning overhead belongs to that '
                                    'update, while final-boundary overhead is excluded from all updates'),
                'completed_updates': len(self._clock_records),
                'sum_world_max_local_elapsed_ns': sum(item['world_max_local_elapsed_ns']
                                                      for item in self._clock_records),
                'records': self._clock_records, 'measurement_overheads': self._clock_overheads,
            }
            with path.open('x', encoding='utf-8') as stream:
                json.dump(payload, stream, indent=2, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
        publication_started = self._now_ns()
        self._vote(publish_timing)
        publication_finished = self._now_ns()

        def publish_receipt():
            rank = dist.get_rank() if dist.is_initialized() else 0
            path = callback.out / 'research_step_wallclock' / f'rank_{rank:05d}_publication.json'
            payload = {'status': 'INCOMPLETE', 'rank': rank,
                       'timing_file_write_and_vote_local_ns': publication_finished - publication_started,
                       'excluded': 'publication receipt write and its vote'}
            with path.open('x', encoding='utf-8') as stream:
                json.dump(payload, stream, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
        self._vote(publish_receipt)


@contextmanager
def _scope_impl(callback, session, *, diagnostic, config, callbacks, training, dcp, callbacks_module):
    """Enable the bridge only inside an explicit guarded fresh 2K replay scope.

    This is not imported by the production trainer.  It rejects known save
    entry points via the existing memory-diagnostic scope, not arbitrary file
    writes or saves through unenumerated APIs. Caller must independently prove
    the source/plan identity, WORLD group timeout and supervisor behavior.
    """
    if (not isinstance(diagnostic, MemoryDiagnostic) or type(callback) is not callbacks_module.ActionTrainCallback
            or not isinstance(session, NoSaveReplaySession) or session._closed
            or getattr(callback, '_no_save_research_bridge', None) is not None
            or callback.resume_iteration is not None or not callback.memory_diagnostic
            or type(callbacks) is not list or len(callbacks) != 1 or callbacks[0] is not callback
            or callback.runtime.loader is not session.loader or callback.runtime.update_buffer is not session.buffer
            or callback.text_only or callback.router_metrics_interval != 1 or callback.flash_mfu_interval != 1
            or callback.loss_reports is None or callback.auxiliary_reports is None
            or (callback.telemetry is not None and callback.telemetry.enabled)
            or not callback.expect_frozen_engram or not callback.expect_cpu_shard_optimizer
            or session.loader.variant not in ('A', 'A_prime', 'B') or session.loader.physical != 2048
            or session.loader.grad_accumulation != {'A': 4, 'A_prime': 4, 'B': 3}.get(session.loader.variant)
            or diagnostic.stop_step > 6 * session.loader._repetitions
            or diagnostic.stop_step > getattr(session.loader, '_max_updates', 6 * session.loader._repetitions)):
        raise ValueError('invalid no-save 2K replay research callback scope')
    settings = config.data.dataset.settings
    p, train = settings.parallel, settings.train
    if ((p.tp, p.pp, p.cp, p.ep, p.etp) != (1, 1, 1, 8, 1)
            or not p.megatron_fsdp or p.megatron_fsdp_version != 2
            or train.global_batch_size != 16 * session.loader.grad_accumulation or train.micro_batch_size != 1
            or train.precision != 'bf16' or train.fp8 is not None or train.fp8_param
            or not dist.is_initialized() or dist.get_world_size() != 16
            or dist.get_world_size(session.dp_group) != 16
            or dist.get_rank(session.dp_group) != dist.get_rank()
            or session.loader.dp_rank != dist.get_rank() or session.loader.dp_size != 16):
        raise ValueError('no-save 2K replay scope requires the guarded WORLD16 BF16 EP8 recipe')
    _validate_native_callback_binding(callback, callbacks_module)
    diagnostic.validate_runtime(config, callbacks)
    bridge = _ResearchBridge(session, callback, callbacks_module)
    bridge._enforce_cuda_synchronize = True
    try:
        with forbid_checkpoint_publication(training, dcp, callbacks_module):
            callback._no_save_research_bridge = bridge
            yield bridge
    finally:
        bridge.active = False
        if getattr(callback, '_no_save_research_bridge', None) is bridge:
            del callback._no_save_research_bridge
        try:
            session.abort()
        except Exception:
            raise RuntimeError('research scope cleanup failed') from None


@contextmanager
def no_save_replay_callback_scope(callback, session, *, diagnostic, config, callbacks, training, dcp, callbacks_module):
    """Enter the fail-closed research scope; setup failure also closes data."""
    if not isinstance(session, NoSaveReplaySession):
        raise TypeError('expected a research replay session')
    try:
        with _scope_impl(callback, session, diagnostic=diagnostic, config=config, callbacks=callbacks,
                         training=training, dcp=dcp, callbacks_module=callbacks_module) as bridge:
            yield bridge
    finally:
        try:
            session.abort()
        except Exception:
            # Teardown failure is not a successful diagnostic.  It must not
            # disclose private loader details through chained exceptions.
            raise RuntimeError('research scope cleanup failed') from None
