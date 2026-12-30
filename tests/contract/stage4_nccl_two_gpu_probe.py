"""Two-rank no-model NCCL research probe. Not a production correctness test."""
from datetime import timedelta
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession


class Loader:
    def __init__(self, rank, mode):
        self.dp_rank, self.dp_size, self.grad_accumulation = rank, 2, 2
        self.rank, self.mode, self.iteration, self.pending = rank, mode, 0, []
        self.aborted = False

    def __next__(self):
        if self.mode == 'stage_error' and self.rank == 1 and len(self.pending) == 1:
            raise ValueError('injected staged fetch failure')
        self.pending.append(object())
        return SimpleNamespace(
            input_ids=torch.arange(8, dtype=torch.int64).reshape(1, 8),
            loss_mask=torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.float32),
            pixel_values=torch.ones(1), image_grid_thw=torch.tensor([[1, 1, 1]]),
            lengths=SimpleNamespace(physical=8), segment_lengths=(8,))

    def _commit_local(self):
        if self.mode == 'commit_error' and self.rank == 1:
            raise ValueError('injected local commit failure')
        self.pending.clear()
        self.iteration += 1

    def abort(self):
        self.aborted = True
        self.pending.clear()


def write_result(rank, **data):
    path = Path(os.environ['STAGE4_TEST_OUT']) / f'rank{rank}.json'
    with path.open('x') as stream:
        json.dump(data, stream, sort_keys=True)
        stream.write('\n')


def progress(rank, event):
    path = Path(os.environ['STAGE4_TEST_OUT']) / f'progress{rank}.jsonl'
    with path.open('a') as stream:
        stream.write(json.dumps({'event': event, 'monotonic_ns': time.monotonic_ns()}) + '\n')
        stream.flush()


def main():
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    mode = os.environ['STAGE4_TEST_MODE']
    if mode not in ('normal', 'stage_error', 'commit_error', 'peer_timeout'):
        raise ValueError('unknown probe mode')
    torch.cuda.set_device(local_rank)
    progress(rank, 'before_init')
    dist.init_process_group('nccl', timeout=timedelta(seconds=8),
                            device_id=torch.device('cuda', local_rank))
    progress(rank, 'initialized')
    loader = Loader(rank, mode)
    session = NoSaveReplaySession(loader, dp_group=dist.group.WORLD,
                                  reduction_device=f'cuda:{local_rank}')
    try:
        if mode == 'peer_timeout':
            dist.barrier()
            progress(rank, 'barrier_complete')
            if rank == 1:
                time.sleep(15)
                session.abort()
                progress(rank, 'session_aborted_without_vote')
                write_result(rank, mode=mode, closed=session._closed, error='peer_did_not_vote')
            else:
                try:
                    progress(rank, 'before_vote')
                    session._agree(False)
                except Exception as exc:
                    session.abort()
                    progress(rank, 'vote_exception_caught')
                    write_result(rank, mode=mode, closed=session._closed, error=type(exc).__name__)
                else:
                    raise AssertionError('missing rank did not trigger collective timeout')
            return
        if mode == 'stage_error':
            try:
                session.begin_update()
            except RuntimeError:
                assert session._closed and loader.aborted and not loader.pending
                write_result(rank, mode=mode, status='expected_failure', iteration=loader.iteration)
            else:
                raise AssertionError('stage failure was not propagated')
            return
        counts = session.begin_update()
        assert counts.ce == 24 and counts.mtp == 24
        assert len(counts.qsa) == 13 and counts.qsa[:12] == (20,) * 12 and counts.qsa[12] == 16
        assert session.buffer.device == torch.device('cuda', local_rank)
        for _ in range(2):
            next(session)
        if mode == 'commit_error':
            try:
                session.commit(optimizer_succeeded=True)
            except RuntimeError:
                assert session._closed and loader.aborted and not loader.pending
                write_result(rank, mode=mode, status='expected_failure', iteration=loader.iteration)
            else:
                raise AssertionError('commit failure was not propagated')
            return
        session.commit(optimizer_succeeded=True)
        assert loader.iteration == 1 and not loader.pending
        session.close()
        write_result(rank, mode=mode, status='pass', iteration=loader.iteration,
                     ce=counts.ce, mtp=counts.mtp, qsa=list(counts.qsa))
    finally:
        progress(rank, 'before_group_destroy')
        dist.destroy_process_group()
        progress(rank, 'group_destroyed')


if __name__ == '__main__':
    main()
