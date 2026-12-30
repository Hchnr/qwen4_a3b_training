"""Synthetic callback lifecycle contracts; no trainer, real samples or GPUs."""
import ast
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput, flash_next_loss
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths
from tools.flash_next_stage4_callback import (_ResearchBridge, _validate_native_callback_binding,
                                              no_save_replay_callback_scope)
from tools.flash_next_stage4_no_save_replay import NoSaveReplayLoader, NoSaveReplaySession
from tools.flash_next_stage4_real_data_audit import check_pack


class Reader:
    def __init__(self, rank=0, variant='B'):
        self.rank, self.variant, self.closed = rank, variant, False

    def read_step(self, step):
        ga = {'A': 4, 'A_prime': 4, 'B': 3}[self.variant]
        return {'step': step, 'target_rank': self.rank, 'variant': self.variant, 'training_authorized': False,
                'packs': [[{'private_id': f'private-{step}-{i}'}] for i in range(ga)]}

    def close(self):
        self.closed = True


def fetch(_):
    ids = torch.arange(6).reshape(1, 6)
    return TokenBatch(ids, ids + 1, torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float32),
                      torch.ones((1, 3)), torch.tensor([[1, 2, 2]]), SequenceLengths(2, 4, 1, 6))


class OptimizerAudit:
    def __init__(self):
        self.before = 0
        self.after = 0

    def before_step(self):
        self.before += 1

    def after_step(self):
        self.after += 1
        return {'tested': True}


def router_record_ast():
    """Execute actual source _router_record against synthetic recorded routes."""
    path = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/callbacks.py'
    tree = ast.parse(path.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'ActionTrainCallback')
    node = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '_router_record')
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
    return namespace['_router_record']


def make(temp, *, rank=0, size=1, variant='B', reader=None, fetch_fn=fetch):
    reader = reader if reader is not None else Reader(rank, variant)
    loader = NoSaveReplayLoader(reader, rank=rank, dp_size=size, variant=variant, fetch=fetch_fn,
                                collate=lambda batches, physical: check_pack(
                                    batches, physical, precompute_mrope=False))
    session = NoSaveReplaySession(loader)
    root = Path(temp)
    trace, router_trace = root / 'trace.jsonl', root / 'router.jsonl'
    ticks = iter((1.0, 3.0))
    audit = FlashRuntimeAudit(root, 1, rank=rank, world_size=size, dp_rank=rank, dp_size=size,
                              synchronize=lambda: None, clock=lambda: next(ticks))
    callback = SimpleNamespace(runtime=SimpleNamespace(loader=loader, update_buffer=session.buffer),
                               resume_iteration=None, _flash_mfu_audit=audit,
                               _cpu_optimizer_audit=OptimizerAudit(), learning_rate=None,
                               _engram=None, loss_reports=[], auxiliary_reports=[],
                               _observe_routers=False,
                               _router_topk={name: 10 for name in [*(f'trunk.{i}' for i in range(48)), 'mtp.0']},
                               _router_counts={},
                               _tp_size=1, router_metrics_interval=1, text_only=False,
                               param_probes={}, vision_forwards=0, out=root, trace=trace,
                               router_trace=router_trace)
    method = router_record_ast()
    callback._router_record = lambda current_loader, iteration: method(callback, current_loader, iteration)
    bridge = _ResearchBridge(session, callback, SimpleNamespace(_sample_tensor=lambda x: x))
    callback._no_save_research_bridge = bridge
    context = SimpleNamespace(train_state=SimpleNamespace(iteration=0),
                              optimizer=SimpleNamespace(param_groups=[{'lr': 0.001}]),
                              skipped_iter=0, loss_dict={'lm loss': torch.tensor(1.25)}, grad_norm=0.5)
    return reader, loader, session, callback, bridge, context


def record_fake_routes(callback, batch):
    # Ten distinct experts receive each synthetic physical token.
    expert_counts = torch.zeros(512, dtype=torch.int64)
    expert_counts[:10] = batch.input_ids.numel()
    for layer in callback._router_counts:
        useful = batch.lengths.physical
        if layer == 'mtp.0':
            offset = tails = 0
            for segment in batch.segment_lengths:
                offset += segment
                tails += int(offset <= batch.lengths.physical)
            useful -= tails
        callback._router_counts[layer].append((batch.input_ids.numel(), expert_counts,
                                               torch.tensor(useful), torch.tensor(useful * 10), torch.tensor(0)))


def consume(session, callback):
    for _ in range(session.loader.grad_accumulation):
        batch = next(session)
        counts = batch_loss_counts(batch)
        output = FlashNextLossOutput.create(torch.ones_like(batch.loss_mask), torch.ones_like(batch.loss_mask),
                                            [torch.tensor(0.25) for _ in range(13)], counts.qsa)
        flash_next_loss(output, batch=batch, global_counts=session.buffer.global_counts,
                        loss_reports=callback.loss_reports, auxiliary_reports=callback.auxiliary_reports)
        callback._flash_mfu_audit.observe(batch, output)
        record_fake_routes(callback, batch)


class CallbackBridgeContract(TestCase):
    def test_same_synthetic_documents_preserve_loss_and_gradient_across_packing(self):
        # CPU scalar loss sanity only; no expert routing, model or GPU claim.
        class SameReader(Reader):
            def read_step(self, step):
                lengths = {'A': (1, 1, 1, 3), 'A_prime': (1, 2, 2, 1), 'B': (2, 2, 2)}[self.variant]
                start, packs = 0, []
                for length in lengths:
                    packs.append([{'private_id': f'private-{step}-{i}', 'number': i}
                                  for i in range(start, start + length)])
                    start += length
                return {'step': step, 'target_rank': self.rank, 'variant': self.variant,
                        'training_authorized': False, 'packs': packs}

        def fetch_same(occurrence):
            ids = torch.arange(6).reshape(1, 6) + occurrence['number'] * 10
            return TokenBatch(ids, ids + 1, torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float32),
                              torch.ones((1, 3)), torch.tensor([[1, 2, 2]]), SequenceLengths(2, 4, 1, 6))

        results = []
        for variant in ('A', 'A_prime', 'B'):
            with TemporaryDirectory() as temp, patch('torch.distributed.get_rank', return_value=0):
                reader = SameReader(0, variant)
                _, loader, session, callback, bridge, context = make(temp, variant=variant,
                                                                       reader=reader, fetch_fn=fetch_same)
                bridge.start(callback, context)
                counts = bridge.begin_step(callback, context)
                self.assertEqual((counts.ce, counts.mtp), (24, 24))
                weight = torch.tensor(0.5, requires_grad=True)
                seen, losses = [], []
                for _ in range(loader.grad_accumulation):
                    batch = next(session)
                    seen.extend(batch.input_ids[0, :batch.lengths.physical].tolist())
                    local = batch_loss_counts(batch)
                    ce = weight * (batch.input_ids.float() + 1) / 1000
                    mtp = ce * 0.3
                    output = FlashNextLossOutput.create(ce, mtp, [weight * (q / 100) for q in local.qsa], local.qsa)
                    numerator, _, _ = flash_next_loss(output, batch=batch, global_counts=counts,
                                                     loss_reports=callback.loss_reports,
                                                     auxiliary_reports=callback.auxiliary_reports)
                    numerator.backward()
                    losses.append(float(numerator.detach()))
                    callback._flash_mfu_audit.observe(batch, output)
                    record_fake_routes(callback, batch)
                bridge.end_step(callback, context)
                results.append((seen, sum(losses), float(weight.grad), counts))
                session.close()
        for seen, loss, grad, counts in results[1:]:
            self.assertEqual(seen, results[0][0])
            self.assertEqual(counts, results[0][3])
            self.assertTrue(math.isclose(loss, results[0][1], rel_tol=1e-6, abs_tol=1e-7))
            self.assertTrue(math.isclose(grad, results[0][2], rel_tol=1e-6, abs_tol=1e-7))

    def test_wallclock_covers_post_optimizer_writes_and_next_step_boundary(self):
        class Clock:
            now = 1_000_000_000
            def __call__(self): return self.now
            def advance(self, seconds): self.now += seconds * 1_000_000_000

        with TemporaryDirectory() as temp, patch('torch.distributed.get_rank', return_value=0):
            _, loader, session, callback, bridge, context = make(temp)
            clock = Clock()
            bridge._now_ns = clock
            audit_ticks = iter((1.0, 2.0, 3.0, 4.0))
            callback._flash_mfu_audit._clock = lambda: next(audit_ticks)
            bridge.start(callback, context)
            bridge.begin_step(callback, context)
            clock.advance(1)  # staging, forward/backward and optimizer
            consume(session, callback)
            bridge.end_step(callback, context)
            clock.advance(2)  # step-end work / diagnostics before next callback
            context.train_state.iteration = 1
            bridge.begin_step(callback, context)
            live = json.loads((Path(temp) / 'research_step_wallclock/iter_0000001/rank_00000.json').read_text())
            self.assertEqual(live['status'], 'INCOMPLETE')
            self.assertEqual(live['record']['iteration'], 1)
            self.assertEqual(live['record']['world_max_local_elapsed_ns'], 3_000_000_000)
            consume(session, callback)
            bridge.end_step(callback, context)
            clock.advance(4)  # final completed update through train-end entry
            context.train_state.iteration = 2
            bridge.finish_training(callback, context)
            report = json.loads((Path(temp) / 'research_step_wallclock/rank_00000.json').read_text())
            self.assertEqual(report['status'], 'INCOMPLETE')
            self.assertEqual([record['local_elapsed_ns'] for record in report['records']],
                             [3_000_000_000, 4_000_000_000])
            self.assertEqual([record['world_max_local_elapsed_ns'] for record in report['records']],
                             [3_000_000_000, 4_000_000_000])
            self.assertEqual([record['end_boundary'] for record in report['records']],
                             ['next_step_entry', 'train_end_entry'])
            self.assertIn('final timing-file publication and its vote', report['excluded'])
            self.assertFalse(report['gpu_completion']['cuda_synchronize_required'])
            self.assertEqual(len(report['measurement_overheads']), 3)
            self.assertEqual(report['completed_updates'], 2)
            self.assertEqual(report['sum_world_max_local_elapsed_ns'], 7_000_000_000)
            receipt = json.loads((Path(temp) / 'research_step_wallclock/rank_00000_publication.json').read_text())
            self.assertEqual(receipt['status'], 'INCOMPLETE')
            self.assertGreaterEqual(receipt['timing_file_write_and_vote_local_ns'], 0)
            final = json.loads((Path(temp) / 'research_step_wallclock/iter_0000002/rank_00000.json').read_text())
            self.assertEqual(final['record']['end_boundary'], 'train_end_entry')
            self.assertEqual(final['record']['world_max_local_elapsed_ns'], 4_000_000_000)
            session.close()

    def test_unfinished_step_cannot_publish_wallclock(self):
        with TemporaryDirectory() as temp, patch('torch.distributed.get_rank', return_value=0):
            _, loader, session, callback, bridge, context = make(temp)
            bridge.start(callback, context)
            bridge.begin_step(callback, context)
            context.train_state.iteration = 1
            with self.assertRaisesRegex(RuntimeError, 'no retry or recovery'):
                bridge.finish_training(callback, context)
            self.assertTrue(session._closed)
            self.assertEqual(loader.iteration, 0)
            self.assertFalse((Path(temp) / 'research_step_wallclock').exists())

    def test_all_2k_comparison_variants_share_same_callback_bridge(self):
        for variant, ga in (('A', 4), ('A_prime', 4), ('B', 3)):
            with self.subTest(variant=variant), TemporaryDirectory() as temp, \
                    patch('torch.distributed.get_rank', return_value=0):
                _, loader, session, callback, bridge, context = make(temp, variant=variant)
                bridge.start(callback, context)
                bridge.begin_step(callback, context)
                consume(session, callback)
                bridge.end_step(callback, context)
                self.assertEqual(loader.iteration, 1)
                self.assertEqual(len(callback.trace.read_text().splitlines()), ga)
                self.assertEqual(json.loads(callback.router_trace.read_text())['microbatches'], ga)
                session.close()

    def test_real_loss_audit_and_geometry_only_trace_commit(self):
        with TemporaryDirectory() as temp, patch('torch.distributed.get_rank', return_value=0):
            reader, loader, session, callback, bridge, context = make(temp)
            self.assertEqual(bridge.start(callback, context), 0)
            bridge.begin_step(callback, context)
            consume(session, callback)
            bridge.end_step(callback, context)
            self.assertEqual(loader.iteration, 1)
            self.assertEqual((callback._cpu_optimizer_audit.before, callback._cpu_optimizer_audit.after), (1, 1))
            records = [json.loads(line) for line in callback.trace.read_text().splitlines()]
            self.assertEqual([record['global_id'] for record in records], [0, 1, 2])
            self.assertTrue(all(record['flash_mfu']['status'] == 'INCOMPLETE' for record in records))
            self.assertEqual(json.loads(callback.router_trace.read_text())['layers'][0]['omitted_assignments'], 0)
            payloads = list(Path(temp).rglob('flash_mfu_runtime/**/*.json'))
            self.assertEqual(len(payloads), 1)
            self.assertEqual(json.loads(payloads[0].read_text())['status'], 'INCOMPLETE')
            for file in Path(temp).rglob('*.json*'):
                self.assertNotIn('private-', file.read_text())
            session.close()
            self.assertTrue(reader.closed)

    def test_invalid_local_loss_fails_before_commit_and_sanitizes(self):
        with TemporaryDirectory() as temp, patch('torch.distributed.get_rank', return_value=0):
            reader, loader, session, callback, bridge, context = make(temp)
            bridge.start(callback, context)
            bridge.begin_step(callback, context)
            consume(session, callback)
            callback.loss_reports[0][0] = float('nan')
            with self.assertRaisesRegex(RuntimeError, 'no retry or recovery'):
                bridge.end_step(callback, context)
            self.assertEqual(loader.iteration, 0)
            self.assertTrue(session._closed and reader.closed)
            self.assertFalse(callback.trace.exists())

    def test_a_well_formed_top9_router_is_still_rejected(self):
        with TemporaryDirectory() as temp, patch('torch.distributed.get_rank', return_value=0):
            reader, loader, session, callback, bridge, context = make(temp)
            bridge.start(callback, context)
            bridge.begin_step(callback, context)
            consume(session, callback)
            callback._router_topk['trunk.0'] = 9
            entries = []
            for physical, _, useful, _, invalid in callback._router_counts['trunk.0']:
                expert_counts = torch.zeros(512, dtype=torch.int64)
                expert_counts[:9] = physical
                entries.append((physical, expert_counts, useful, useful * 9, invalid))
            callback._router_counts['trunk.0'] = entries
            with self.assertRaisesRegex(RuntimeError, 'no retry or recovery'):
                bridge.end_step(callback, context)
            self.assertEqual(loader.iteration, 0)
            self.assertTrue(session._closed and reader.closed)
            self.assertFalse(callback.trace.exists())

    def test_default_production_callback_still_rejects_fake_state(self):
        path = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/callbacks.py'
        tree = ast.parse(path.read_text())
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'ActionTrainCallback')
        node = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'on_train_start')
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
        with TemporaryDirectory() as temp:
            _, loader, session, _, _, _ = make(temp)
            callback = SimpleNamespace(native_fault_diagnostics=False, flash_mfu_interval=0,
                                       resume_iteration=None,
                                       runtime=SimpleNamespace(loader=loader, update_buffer=session.buffer))
            with self.assertRaisesRegex(RuntimeError, 'cannot checkpoint'):
                namespace['on_train_start'](callback, SimpleNamespace(train_state=SimpleNamespace(iteration=0)))
            session.close()

    def test_actual_native_step_methods_delegate_only_with_explicit_bridge(self):
        path = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/callbacks.py'
        tree = ast.parse(path.read_text())
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'ActionTrainCallback')
        names = {'on_train_step_start', 'on_train_step_end', 'on_train_end', 'on_checkpoint_saved'}
        nodes = [x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name in names]
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), namespace)
        calls = []
        bridge = SimpleNamespace(begin_step=lambda callback, context: calls.append(('begin', context)),
                                 end_step=lambda callback, context: calls.append(('end', context)),
                                 finish_training=lambda callback, context: calls.append(('finish', context)))
        callback = SimpleNamespace(_no_save_research_bridge=bridge, _frozen_engram=None,
                                   _router_hooks=[], telemetry=None)
        context = object()
        namespace['on_train_step_start'](callback, context)
        namespace['on_train_step_end'](callback, context)
        namespace['on_train_end'](callback, context)
        self.assertEqual(calls, [('begin', context), ('end', context), ('finish', context)])
        with self.assertRaisesRegex(RuntimeError, 'forbids checkpoint'):
            namespace['on_checkpoint_saved'](callback, context)

    def test_invalid_scope_closes_private_session_before_entry(self):
        with TemporaryDirectory() as temp:
            reader, _, session, callback, _, _ = make(temp)
            with self.assertRaisesRegex(ValueError, 'invalid no-save'):
                with no_save_replay_callback_scope(callback, session, diagnostic=None, config=None,
                                                   callbacks=[callback], training=None, dcp=None,
                                                   callbacks_module=SimpleNamespace(ActionTrainCallback=object)):
                    self.fail('invalid scope must not open')
            self.assertTrue(session._closed and reader.closed)

    def test_native_source_drift_and_instance_method_replacement_are_rejected(self):
        class Callback:
            def on_train_start(self, _context): pass
            def on_train_step_start(self, _context): pass
            def on_train_step_end(self, _context): pass
            def on_train_end(self, _context): pass
            def on_checkpoint_saved(self, _context): pass
            def _router_record(self, _loader, _iteration): pass
            def _count_routes(self, *_args): pass
        callback = Callback()
        source = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/callbacks.py'
        module = SimpleNamespace(__file__=str(source))
        _validate_native_callback_binding(callback, module)
        callback._router_record = lambda *_args: None
        with self.assertRaisesRegex(ValueError, 'method differs'):
            _validate_native_callback_binding(callback, module)
        with TemporaryDirectory() as temp:
            changed = Path(temp) / 'callbacks.py'
            changed.write_text(source.read_text() + '\n# changed\n')
            with self.assertRaisesRegex(ValueError, 'source differs'):
                _validate_native_callback_binding(Callback(), SimpleNamespace(__file__=str(changed)))

    def test_scoped_callback_rejects_save_and_restores_original_entry_points(self):
        with TemporaryDirectory() as temp:
            _, loader, session, _, _, _ = make(temp)
            loader.dp_size = 16
            class Callback:
                def on_train_start(self, _context): pass
                def on_train_step_start(self, _context): pass
                def on_train_step_end(self, _context): pass
                def on_train_end(self, _context): pass
                def on_checkpoint_saved(self, _context): pass
                def _router_record(self, _loader, _iteration): pass
                def _count_routes(self, *_args): pass
            callback = Callback()
            callback.runtime = SimpleNamespace(loader=loader, update_buffer=session.buffer)
            callback.resume_iteration, callback.memory_diagnostic = None, True
            callback.text_only, callback.router_metrics_interval, callback.flash_mfu_interval = False, 1, 1
            callback.loss_reports, callback.auxiliary_reports = [], []
            callback.telemetry, callback.expect_frozen_engram, callback.expect_cpu_shard_optimizer = None, True, True
            callback.out = Path(temp)
            settings = SimpleNamespace(
                model=SimpleNamespace(is_flash_next=True, freeze_ngram_embeddings=True),
                parallel=SimpleNamespace(tp=1, pp=1, cp=1, ep=8, etp=1,
                                         megatron_fsdp=True, megatron_fsdp_version=2),
                train=SimpleNamespace(global_batch_size=48, micro_batch_size=1, precision='bf16', fp8=None,
                                      fp8_param=False, optimizer_cpu_offload=True, cpu_optimizer_bucket_bytes=8,
                                      flash_streaming_dcp=False))
            config = SimpleNamespace(data=SimpleNamespace(dataset=SimpleNamespace(settings=settings)),
                                     train=SimpleNamespace(exit_interval=1), checkpoint=SimpleNamespace())
            diagnostic = MemoryDiagnostic(output=Path(temp), init=Path(temp), proof=Path(temp), stop_step=1)
            calls = []
            original = lambda *_args: calls.append('unexpected')
            training = SimpleNamespace(**{name: original for name in
                ('save_checkpoint', 'save_checkpoint_and_time', 'save_grads', 'save_activations',
                 'save_tokens_per_expert', 'save_dgrads')})
            dcp = SimpleNamespace(save=original, save_state_dict=original)
            callback_module = SimpleNamespace(ActionTrainCallback=Callback, publish_completion=original,
                                              __file__=str(Path(__file__).resolve().parents[2] /
                                                           'src/qwen_sft/megatron/callbacks.py'))
            reader2, loader2, session2, _, _, _ = make(temp)
            loader2.dp_size = 16
            reader3, loader3, session3, _, _, _ = make(temp)
            loader3.dp_size = 16
            reader4, loader4, session4, _, _, _ = make(temp)
            loader4.dp_size = 16
            reader5, loader5, session5, _, _, _ = make(temp)
            loader5.dp_size, loader5._max_updates = 16, 0
            with patch('torch.distributed.is_initialized', return_value=True), \
                 patch('torch.distributed.get_world_size', return_value=16), \
                 patch('torch.distributed.get_rank', return_value=0):
                with no_save_replay_callback_scope(callback, session, diagnostic=diagnostic, config=config,
                                                   callbacks=[callback], training=training, dcp=dcp,
                                                   callbacks_module=callback_module):
                    with self.assertRaisesRegex(RuntimeError, 'forbids checkpoint'):
                        training.save_checkpoint()
                    with self.assertRaisesRegex(RuntimeError, 'forbids checkpoint'):
                        dcp.save()
                    with self.assertRaisesRegex(RuntimeError, 'forbids checkpoint'):
                        callback_module.publish_completion()
                    self.assertTrue(hasattr(callback, '_no_save_research_bridge'))
                self.assertFalse(hasattr(callback, '_no_save_research_bridge'))
                self.assertTrue(session._closed)
                self.assertIs(training.save_checkpoint, original)
                self.assertIs(dcp.save, original)
                self.assertEqual(calls, [])
                callback.runtime = SimpleNamespace(loader=loader2, update_buffer=session2.buffer)
                with self.assertRaisesRegex(ValueError, 'invalid no-save'):
                    with no_save_replay_callback_scope(callback, session2, diagnostic=diagnostic, config=config,
                                                       callbacks=[callback, object()], training=training, dcp=dcp,
                                                       callbacks_module=callback_module):
                        self.fail('unbound callback must not be accepted')
                self.assertTrue(reader2.closed and session2._closed)
                callback.runtime = SimpleNamespace(loader=loader3, update_buffer=session3.buffer)
                callback.telemetry = SimpleNamespace(enabled=True)
                with self.assertRaisesRegex(ValueError, 'invalid no-save'):
                    with no_save_replay_callback_scope(callback, session3, diagnostic=diagnostic, config=config,
                                                       callbacks=[callback], training=training, dcp=dcp,
                                                       callbacks_module=callback_module):
                        self.fail('telemetry must not be allowed in research scope')
                self.assertTrue(reader3.closed and session3._closed)
                callback.runtime = SimpleNamespace(loader=loader4, update_buffer=session4.buffer)
                callback.telemetry = None
                settings.train.fp8 = 'hybrid'
                with self.assertRaisesRegex(ValueError, 'WORLD16 BF16 EP8'):
                    with no_save_replay_callback_scope(callback, session4, diagnostic=diagnostic, config=config,
                                                       callbacks=[callback], training=training, dcp=dcp,
                                                       callbacks_module=callback_module):
                        self.fail('FP8 must not be accepted')
                self.assertTrue(reader4.closed and session4._closed)
                settings.train.fp8 = None
                callback.runtime = SimpleNamespace(loader=loader5, update_buffer=session5.buffer)
                with self.assertRaisesRegex(ValueError, 'invalid no-save'):
                    with no_save_replay_callback_scope(callback, session5, diagnostic=diagnostic, config=config,
                                                       callbacks=[callback], training=training, dcp=dcp,
                                                       callbacks_module=callback_module):
                        self.fail('diagnostic must not exceed the fresh replay limit')
                self.assertTrue(reader5.closed and session5._closed)


if __name__ == '__main__':
    main()
