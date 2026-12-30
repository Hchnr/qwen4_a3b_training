"""CPU-only verification that one rank's affinity rejection reaches peers."""
import multiprocessing
import tempfile
import unittest
from pathlib import Path


def _child(rank, rendezvous, queue):
    from unittest.mock import patch
    import torch.distributed as dist
    from qwen_sft.megatron.flash_next import diagnostic_affinity as a

    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        with patch.object(a, 'requested_affinity', return_value='rank12'), \
                patch.object(a, 'local_topology', return_value={'rank': rank}), \
                patch.object(a, 'make_plan', return_value={0: [1], 1: [1]}), \
                patch.object(a, '_thread_masks', return_value={10: {1} if rank == 0 else {2}}), \
                patch.object(a.os, 'sched_setaffinity') as bind:
            try:
                a.bind_diagnostic_affinity([], output='/unused')
            except RuntimeError as exc:
                queue.put((rank, 'preflight failed across WORLD' in str(exc), not bind.called))
            else:
                queue.put((rank, False, not bind.called))
    finally:
        dist.destroy_process_group()


def check_failure(tmp_path):
    ctx = multiprocessing.get_context('spawn')
    queue = ctx.Queue()
    ps = [ctx.Process(target=_child, args=(i, str(tmp_path / 'gloo'), queue)) for i in range(2)]
    for p in ps: p.start()
    for p in ps: p.join(timeout=60)
    try:
        assert all(not p.is_alive() and p.exitcode == 0 for p in ps)
        assert sorted(queue.get(timeout=3) for _ in ps) == [(0, True, True), (1, True, True)]
    finally:
        for p in ps:
            if p.is_alive(): p.terminate()
            p.join(timeout=3)


class TestGloo(unittest.TestCase):
    def test_one_rank_preflight_failure_reaches_all_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            check_failure(Path(tmp))
