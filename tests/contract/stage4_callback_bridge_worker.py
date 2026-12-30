"""Synthetic WORLD2/Gloo callback lifecycle and coordinated failure probe."""
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'unit'))
from test_stage4_callback_bridge import consume, make


def run_case(root, rank, size, name):
    directory = root / name / f'rank{rank}'
    directory.mkdir(parents=True, exist_ok=False)
    variant = {'success_A': 'A', 'success_A_prime': 'A_prime'}.get(name, 'B')
    reader, loader, session, callback, bridge, context = make(directory, rank=rank, size=size, variant=variant)
    assert bridge.start(callback, context) == 0
    bridge.begin_step(callback, context)
    consume(session, callback)
    if name == 'invalid_loss' and rank == 1:
        callback.loss_reports[0][0] = float('nan')
    if name == 'invalid_router' and rank == 1:
        entry = callback._router_counts['trunk.0'][0]
        callback._router_counts['trunk.0'][0] = (*entry[:4], entry[4] + 1)
    if name == 'trace_failure' and rank == 1:
        # Opening an existing directory as a trace file fails after commit.
        callback.trace = directory
    if name == 'delay_timing' and rank == 1:
        original_router = callback._router_record
        def delayed_router(*args):
            time.sleep(0.20)
            return original_router(*args)
        callback._router_record = delayed_router
    should_fail = not (name.startswith('success') or name == 'delay_timing')
    audit_patch = (patch.object(callback._flash_mfu_audit, 'commit', side_effect=OSError('private-test-detail'))
                   if name == 'audit_failure' and rank == 1 else patch.object(
                       callback._flash_mfu_audit, 'commit', wraps=callback._flash_mfu_audit.commit))
    failed = False
    with audit_patch:
        try:
            bridge.end_step(callback, context)
        except RuntimeError as exc:
            assert 'private-test-detail' not in str(exc)
            failed = True
    assert failed == should_fail, (name, rank, failed)
    if name.startswith('success') or name in ('audit_failure', 'trace_failure', 'delay_timing'):
        assert loader.iteration == 1
    else:
        assert loader.iteration == 0
    if should_fail:
        assert session._closed and reader.closed
        if name != 'trace_failure':
            assert not callback.trace.exists()
    else:
        assert not session._closed
        records = [json.loads(line) for line in callback.trace.read_text().splitlines()]
        assert len(records) == loader.grad_accumulation
        assert all(row['flash_mfu']['status'] == 'INCOMPLETE' for row in records)
    if name == 'delay_timing':
        if rank == 1:
            time.sleep(0.15)  # final boundary must include this post-update delay
        context.train_state.iteration = 1
        bridge.finish_training(callback, context)
        timing = json.loads((directory / f'research_step_wallclock/rank_{rank:05d}.json').read_text())
        assert timing['status'] == 'INCOMPLETE' and not timing['gpu_completion']['cuda_synchronize_required']
        assert timing['records'][0]['world_max_local_elapsed_ns'] >= 300_000_000
        assert timing['records'][0]['end_boundary'] == 'train_end_entry'
        assert len(timing['measurement_overheads']) == 2
        maxima = [None] * size
        dist.all_gather_object(maxima, timing['records'][0]['world_max_local_elapsed_ns'])
        assert len(set(maxima)) == 1
        locals_ = [None] * size
        dist.all_gather_object(locals_, timing['records'][0]['local_elapsed_ns'])
        assert maxima[0] == max(locals_)
    for file in directory.rglob('*.json*'):
        data = file.read_text()
        assert 'private-' not in data and 'private-test-detail' not in data
    session.close()


def clock_mismatch(root, rank, size):
    directory = root / 'clock_mismatch' / f'rank{rank}'
    directory.mkdir(parents=True, exist_ok=False)
    reader, loader, session, callback, bridge, context = make(directory, rank=rank, size=size)
    bridge.start(callback, context)
    bridge.begin_step(callback, context)
    consume(session, callback)
    bridge.end_step(callback, context)
    if rank == 1:
        bridge._clock_committed = False  # emulate missing local completion evidence
    context.train_state.iteration = 1
    try:
        bridge.finish_training(callback, context)
    except RuntimeError:
        pass
    else:
        raise AssertionError('missing timing evidence must fail all ranks')
    assert loader.iteration == 1 and session._closed and reader.closed
    assert not (directory / 'research_step_wallclock').exists()


def clock_live_record(root, rank, size):
    directory = root / 'clock_live' / f'rank{rank}'
    directory.mkdir(parents=True, exist_ok=False)
    reader, loader, session, callback, bridge, context = make(directory, rank=rank, size=size)
    ticks = iter((1.0, 2.0, 3.0, 4.0))
    callback._flash_mfu_audit._clock = lambda: next(ticks)
    bridge.start(callback, context)
    bridge.begin_step(callback, context)
    consume(session, callback)
    bridge.end_step(callback, context)
    context.train_state.iteration = 1
    bridge.begin_step(callback, context)
    path = directory / f'research_step_wallclock/iter_0000001/rank_{rank:05d}.json'
    record = json.loads(path.read_text())
    assert record['status'] == 'INCOMPLETE' and record['record']['iteration'] == 1
    assert record['record']['end_boundary'] == 'next_step_entry'
    assert not (directory / f'research_step_wallclock/rank_{rank:05d}.json').exists()
    # Simulate a stopped run before the final train-end boundary; the already
    # published per-step record must remain explicitly incomplete.
    session.abort()
    assert loader.iteration == 1 and reader.closed and path.exists()


def main():
    root = Path(sys.argv[1])
    dist.init_process_group('gloo', timeout=timedelta(seconds=30))
    rank, size = dist.get_rank(), dist.get_world_size()
    assert size == 2
    if len(sys.argv) == 3 and sys.argv[2] == 'hard-failure':
        directory = root / f'hard-rank{rank}'
        directory.mkdir(parents=True, exist_ok=False)
        # Only this test's process identity, never model/data content.
        stat = Path(f'/proc/{os.getpid()}/stat').read_text()
        start = int(stat[stat.rfind(')') + 2:].split()[19])
        (root / f'hard-pid{rank}.json').write_text(json.dumps({'pid': os.getpid(), 'start': start}))
        _, _, session, callback, bridge, context = make(directory, rank=rank, size=size)
        bridge.start(callback, context)
        bridge.begin_step(callback, context)
        consume(session, callback)
        dist.barrier()
        if rank == 1:
            os._exit(71)
        # May be interrupted by torchrun before _vote returns; no rollback or
        # local callback failure result is asserted for hard process death.
        bridge.end_step(callback, context)
        raise RuntimeError('surviving rank must not commit after peer death')
    for name in ('success_A', 'success_A_prime', 'success', 'invalid_loss', 'invalid_router',
                 'audit_failure', 'trace_failure', 'delay_timing'):
        run_case(root, rank, size, name)
        dist.barrier()
    clock_mismatch(root, rank, size)
    dist.barrier()
    clock_live_record(root, rank, size)
    dist.barrier()
    (root / f'world2-rank{rank}.json').write_text(json.dumps({'rank': rank, 'status': 'PASS'}))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
