"""Synthetic only: research replay uses real TokenBatch/collator and Gloo."""
import ast
from datetime import timedelta
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths
from tools.flash_next_stage4_no_save_replay import NoSaveReplayLoader, NoSaveReplaySession, SixKPlanReader
from tools.flash_next_stage4_real_data_audit import check_pack


class FakeReader:
    def __init__(self, rank, variant):
        self.rank, self.variant, self.closed = rank, variant, False

    def read_step(self, step):
        docs = [{'sample': {'id': i, 'step': step, 'sequence_length': 6, 'vision_tokens': 1},
                 'origin_rank': self.rank} for i in range(6)]
        cuts = {'A': (2, 4, 5), 'A_prime': (2, 4, 5), 'B': (2, 4), 'C': (3,)}[self.variant]
        points = (0, *cuts, len(docs))
        return {'step': step, 'target_rank': self.rank, 'variant': self.variant,
                'training_authorized': False,
                'packs': [docs[a:b] for a, b in zip(points, points[1:])]}

    def close(self):
        self.closed = True


def fake_fetch(occurrence):
    n = occurrence['sample']['id']
    ids = torch.arange(n * 10 + 1, n * 10 + 7).reshape(1, 6) + 100 * occurrence['sample']['step']
    return TokenBatch(ids, ids + 1, torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float32),
                      torch.full((1, 3), n, dtype=torch.float32), torch.tensor([[1, 2, 2]]),
                      SequenceLengths(2, 4, 1, 6))


def real_collate(batches, physical):
    return check_pack(batches, physical, precompute_mrope=False)


def make(rank=0, size=1, variant='A', fetch=fake_fetch, repetitions=1):
    reader = FakeReader(rank, 'C' if variant == 'D' else variant)
    if variant == 'D':
        reader = SixKPlanReader(reader)
    loader = NoSaveReplayLoader(reader, rank=rank, dp_size=size, variant=variant,
                                fetch=fetch, collate=real_collate, repetitions=repetitions)
    return reader, loader, NoSaveReplaySession(loader, trunk_qsa_layers=2)


@pytest.mark.parametrize('variant,ga,length', [('A', 4, 2048), ('A_prime', 4, 2048),
                                                ('B', 3, 2048), ('C', 2, 3072), ('D', 1, 6144)])
def test_real_collator_six_steps_no_save_start_and_commit(variant, ga, length):
    reader, loader, session = make(variant=variant)
    assert session.check_no_save_start(0, no_save=True) == 0
    with pytest.raises(RuntimeError, match='explicit no-save'):
        session.check_no_save_start(0, no_save=False)
    # This is the actual unconditional call made by on_train_start; it fails.
    with pytest.raises(RuntimeError, match='cannot checkpoint'):
        session.buffer.save_state()
    with pytest.raises(RuntimeError, match='cannot restore'):
        session.buffer.restore_state({'iteration': 0})
    for step in range(6):
        counts = session.begin_update()
        assert counts.ce == 24 and counts.mtp == 24 and counts.qsa == (18, 18, 12)
        assert loader.iteration == step and len(loader.pending) == ga
        batches = [next(session) for _ in range(ga)]
        assert all(isinstance(batch, TokenBatch) and batch.input_ids.shape == (1, length) for batch in batches)
        assert sum(batch.lengths.physical for batch in batches) == 36
        with pytest.raises(RuntimeError, match='trace serialization'):
            loader.pending[0].to_record()
        session.commit(optimizer_succeeded=True)
        assert loader.iteration == step + 1 and not loader.pending
    with pytest.raises(RuntimeError, match='staging failed'):
        session.begin_update()
    assert reader.closed


def test_partial_consume_abort_and_private_exception_sanitization():
    reader, loader, session = make()
    session.begin_update()
    next(session)
    with pytest.raises(RuntimeError, match='transaction failed'):
        session.commit(optimizer_succeeded=True)
    assert reader.closed and loader.iteration == 0 and not loader.pending
    with pytest.raises(RuntimeError, match='closed'):
        session.begin_update()
    def fail(_):
        raise ValueError('synthetic secret identifier')
    reader, loader, session = make(fetch=fail)
    with pytest.raises(RuntimeError) as exc:
        session.begin_update()
    assert 'synthetic secret identifier' not in str(exc.value)
    assert exc.value.__cause__ is not None
    assert 'synthetic secret identifier' not in str(exc.value.__cause__)
    assert reader.closed and not loader.pending


def test_explicit_six_step_repeat_preserves_all_variant_documents_and_counts():
    reference = None
    for variant in ('A', 'A_prime', 'B', 'C', 'D'):
        _, loader, session = make(variant=variant, repetitions=9)
        histories = []
        for _ in range(50):
            counts = session.begin_update()
            batches = [next(session) for _ in range(loader.grad_accumulation)]
            tokens = torch.cat([batch.input_ids[:, :batch.lengths.physical] for batch in batches], dim=1)
            histories.append((tokens.tolist(), counts))
            session.commit(optimizer_succeeded=True)
        summary = loader.replay_summary()
        assert summary['locally_applied_updates'] == 50 and summary['declared_repetitions'] == 9
        assert summary['local_source_step_usage'] == {10: 9, 11: 9, 12: 8, 13: 8, 14: 8, 15: 8}
        assert histories[0] == histories[6] and histories[1] == histories[7]
        if reference is None:
            reference = histories
        assert histories == reference
        with pytest.raises(RuntimeError, match='cannot checkpoint'):
            loader.save_state()
        session.close()


def test_repeat_plan_preflight_failure_closes_reader():
    reader = FakeReader(0, 'A')
    original = reader.read_step
    def invalid(step):
        plan = original(step)
        if step == 13:
            plan['training_authorized'] = True
        return plan
    reader.read_step = invalid
    with pytest.raises(RuntimeError, match='repeat setup failed'):
        NoSaveReplayLoader(reader, rank=0, dp_size=1, variant='A', fetch=fake_fetch,
                           collate=real_collate, repetitions=9)
    assert reader.closed


def test_research_start_rejects_iteration_mismatch_and_raw_commit():
    _, loader, session = make()
    for item in (loader, session):
        with pytest.raises(RuntimeError, match='cannot be serialized'):
            pickle.dumps(item)
    with pytest.raises(RuntimeError, match='start iteration differ'):
        session.check_no_save_start(1, no_save=True)
    with pytest.raises(RuntimeError, match='coordinated commit'):
        loader.commit_update(1)
    session.begin_update()
    with pytest.raises(RuntimeError, match='only before staging'):
        session.check_no_save_start(0, no_save=True)
    session.abort()


def test_exact_current_callback_method_rejects_replay_state():
    # Execute the unmodified current on_train_start method AST without loading
    # Megatron; its unconditional buffer.save_state call happens before model
    # inspection.  This tests the source method body, not a live trainer.
    path = Path(__file__).resolve().parents[2] / 'src/qwen_sft/megatron/callbacks.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ActionTrainCallback')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'on_train_start')
    source = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = {}
    exec(compile(source, str(path), 'exec'), namespace)
    _, loader, session = make()
    callback = SimpleNamespace(native_fault_diagnostics=False, flash_mfu_interval=0,
                               resume_iteration=None,
                               runtime=SimpleNamespace(loader=loader, update_buffer=session.buffer))
    context = SimpleNamespace(train_state=SimpleNamespace(iteration=0))
    with pytest.raises(RuntimeError, match='cannot checkpoint'):
        namespace['on_train_start'](callback, context)
    assert session.check_no_save_start(context.train_state.iteration, no_save=True) == 0
    session.close()


@pytest.mark.parametrize('ending', ['close', 'abort', 'fetch_failure'])
@pytest.mark.parametrize('variant', ['A', 'D'])
def test_fixed_source_factory_passes_owner_and_closes_runtime(monkeypatch, ending, variant):
    from qwen_sft.data.action58 import LoaderRuntime
    from qwen_sft.data import schedule
    from tools import flash_next_stage4_private_replay as private
    from tools import flash_next_stage4_real_data_audit as audit

    seen, closed = [], []
    monkeypatch.setattr(private, 'PrivateReplayReader', lambda *a, rank, variant, **kw: FakeReader(rank, variant))
    monkeypatch.setattr(schedule, 'EpisodeSharder', lambda blocks, **kw: (blocks, kw))
    def check(occurrence, base, sharders):
        seen.append((occurrence['origin_rank'], sharders[0][1]['total_streams']))
        if ending == 'fetch_failure':
            raise ValueError('synthetic private sample')
        return SimpleNamespace(batch=fake_fetch(occurrence))
    monkeypatch.setattr(audit, 'check_occurrence', check)
    base = SimpleNamespace(schedule=SimpleNamespace(mode='fixed', seed=3), dp_size=16, dp_rank=7,
                           physical_workers=0, prefetch_limit=0, iteration=0, pending=(),
                           _started=False, _closed=False, _workers={0: 2},
                           _sharders={0: SimpleNamespace(blocks=[(0, 2)])},
                           close=lambda: closed.append('loader'))
    runtime = LoaderRuntime(loader=base, readers=[SimpleNamespace(close=lambda: closed.append('reader'))])
    args = dict(directory='/tmp/unused', trace_root='/unused', redacted_archive='/unused',
                archive_sha256='a' * 64, rank=7, variant=variant, base_loader=base, base_runtime=runtime,
                precompute_mrope=False)
    loader = NoSaveReplayLoader.from_private_sources(**args)
    if ending == 'fetch_failure':
        with pytest.raises(RuntimeError, match='private replay fetch or collation failed'):
            next(loader)
        assert seen == [(7, 32)]
    else:
        batch = next(loader)
        assert isinstance(batch, TokenBatch) and seen == [(7, 32)] * (6 if variant == 'D' else 2)
        assert batch.input_ids.shape == (1, 6144 if variant == 'D' else 2048)
        getattr(loader, ending)()
    assert closed == ['loader', 'reader']
    base._started = True
    with pytest.raises(ValueError, match='unused synchronous'):
        NoSaveReplayLoader.from_private_sources(**args)
    base._started = False
    args['base_runtime'] = LoaderRuntime()
    with pytest.raises(ValueError, match='unused synchronous'):
        NoSaveReplayLoader.from_private_sources(**args)


def test_factory_setup_failure_and_close_failure_release_other_readers(monkeypatch):
    from qwen_sft.data.action58 import LoaderRuntime
    from tools import flash_next_stage4_private_replay as private

    closed = []
    base = SimpleNamespace(schedule=SimpleNamespace(mode='fixed'), dp_size=16, dp_rank=0,
                           physical_workers=0, prefetch_limit=0, iteration=0, pending=(),
                           _started=False, _closed=False, close=lambda: closed.append('loader'))
    def bad_reader():
        closed.append('reader0')
        raise ValueError('synthetic private close details')
    runtime = LoaderRuntime(loader=base, readers=[SimpleNamespace(close=bad_reader),
                                                 SimpleNamespace(close=lambda: closed.append('reader1'))])
    def fail(*args, **kwargs):
        raise ValueError('synthetic private source details')
    monkeypatch.setattr(private, 'PrivateReplayReader', fail)
    with pytest.raises(RuntimeError, match='private replay setup failed') as exc:
        NoSaveReplayLoader.from_private_sources(directory='/tmp/unused', trace_root='/unused',
            redacted_archive='/unused', archive_sha256='a' * 64, rank=0, variant='A',
            base_loader=base, base_runtime=runtime)
    assert 'synthetic private' not in str(exc.value)
    assert closed == ['loader', 'reader0', 'reader1']


def _distributed_rank(rank, rendezvous, mode, directory):
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method='file://' + rendezvous,
                            rank=rank, world_size=2, timeout=timedelta(seconds=8))
    try:
        def fetch(item):
            if mode in ('fetch_failure', 'fetch_failure_d') and rank == 1:
                raise ValueError('private sample details')
            return fake_fetch(item)
        _, loader, session = make(rank, 2, 'D' if mode == 'fetch_failure_d' else 'B', fetch)
        if mode in ('fetch_failure', 'fetch_failure_d'):
            with pytest.raises(RuntimeError, match='staging failed'):
                session.begin_update()
            assert loader.iteration == 0 and not loader.pending and session._closed
        else:
            counts = session.begin_update()
            assert counts.ce == 48 and counts.mtp == 48 and counts.qsa == (36, 36, 24)
            for _ in range(3):
                next(session)
            if mode == 'peer_death' and rank == 1:
                os._exit(77)
            if mode == 'commit_failure' and rank == 1:
                def fail():
                    raise OSError('injected private failure')
                loader._commit_local = fail
            if mode in ('peer_death', 'commit_failure', 'prepare_reject'):
                with pytest.raises(RuntimeError, match='transaction failed'):
                    session.commit(optimizer_succeeded=not (mode == 'prepare_reject' and rank == 1))
                assert session._closed and not loader.pending
                if mode == 'commit_failure':
                    # Rank 0 applied locally before seeing rank 1's failure.
                    # Poison, not fictitious rollback, is the only guarantee.
                    assert loader.iteration == (1 if rank == 0 else 0)
                else:
                    assert loader.iteration == 0
                with pytest.raises(RuntimeError, match='closed'):
                    session.begin_update()
            else:
                session.commit(optimizer_succeeded=True)
                assert loader.iteration == 1 and not loader.pending
                session.close()
        (Path(directory) / f'rank{rank}.ok').write_text('passed')
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('mode', ['success', 'fetch_failure', 'fetch_failure_d',
                                 'prepare_reject', 'commit_failure', 'peer_death'])
def test_two_rank_gloo_commit_and_faults(tmp_path, mode):
    rendezvous = str(tmp_path / 'rendezvous')
    procs = [subprocess.Popen([sys.executable, __file__, str(rank), rendezvous, mode, str(tmp_path)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                                   'PYTHONPATH': str(Path(__file__).resolve().parents[2]) + os.pathsep
                                   + os.environ.get('PYTHONPATH', '')})
             for rank in (0, 1)]
    try:
        for rank, process in enumerate(procs):
            stdout, stderr = process.communicate(timeout=40)
            expected = 77 if mode == 'peer_death' and rank == 1 else 0
            assert process.returncode == expected, (rank, stdout.decode(), stderr.decode())
            if expected == 0:
                assert (tmp_path / f'rank{rank}.ok').read_text() == 'passed'
    finally:
        for process in procs:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == '__main__':
    _distributed_rank(int(sys.argv[1]), *sys.argv[2:])
