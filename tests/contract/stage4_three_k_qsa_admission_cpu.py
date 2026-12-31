"""Bounded CPU/Gloo WORLD16 synthetic test; no model, GPU, proof or MFU."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
from dataclasses import replace
from datetime import timedelta
import socket
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession

from qwen_sft.megatron.flash_next.three_k_qsa_model_observer import (
    create_world16_model_observer, preflight_observed_model, preflight_observed_update,
)

from qwen_sft.megatron.flash_next.three_k_qsa_admission import (
    ThreeKQSAObserved, agree_model_state_world16, agree_staged_batches, agree_world16, check_staged_batches,
    preflight_no_save_update,
)


def batch(real, segments):
    mask = torch.zeros((1, 3072), dtype=torch.float32)
    mask[0, 0] = 1
    return SimpleNamespace(
        input_ids=torch.zeros((1, 3072), dtype=torch.long), loss_mask=mask,
        lengths=SimpleNamespace(physical=real), segment_lengths=segments,
        pixel_values=torch.ones((4, 8)), image_grid_thw=torch.tensor([[1, 2, 2]]))


def run_rank(rank, port):
    torch.set_num_threads(1)
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group('gloo', rank=rank, world_size=16, timeout=timedelta(seconds=30))
    try:
        base = ThreeKQSAObserved()
        for mode in (base, replace(base, packed_shortcut=True, implicit_dense=True)):
            assert agree_world16(mode, group=dist.group.WORLD, device='cpu') == mode
        ga4 = replace(base, accumulation=4)
        assert agree_world16(ga4, group=dist.group.WORLD, device='cpu') == ga4
        try:
            agree_world16(base if rank == 15 else ga4, group=dist.group.WORLD, device='cpu')
        except RuntimeError:
            pass
        else:
            raise AssertionError('mixed GA2/GA4 must fail on every rank')
        a_prime = replace(base, physical_tokens=2048, accumulation=4)
        assert agree_model_state_world16(a_prime, group=dist.group.WORLD, device='cpu') == a_prime
        try:
            agree_model_state_world16(base if rank == 15 else a_prime,
                                      group=dist.group.WORLD, device='cpu')
        except RuntimeError:
            pass
        else:
            raise AssertionError('mixed A-prime/B model geometry must fail on every rank')
        for bad in ('flag', 'implicit', 'budget', 'invalid', 'short', 'padding', 'mask'):
            mode = base
            if rank == 15 and bad == 'flag':
                mode = replace(base, packed_shortcut=True)
            if rank == 15 and bad == 'implicit':
                mode = replace(base, implicit_dense=True)
            if rank == 15 and bad == 'budget':
                mode = replace(base, budget_tokens=1024)
            if rank == 15 and bad == 'invalid':
                mode = replace(base, packed_shortcut='1')
            if bad in ('flag', 'implicit', 'budget', 'invalid'):
                try:
                    agree_world16(mode, group=dist.group.WORLD, device='cpu')
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('every rank must reject invalid or differing mode')
                continue
            items = [batch(2051, (2051, 1021)), batch(2556, (1101, 843, 612, 516))]
            if rank == 15:
                if bad == 'short':
                    items[0] = batch(2052, (2052, 1020))
                elif bad == 'padding':
                    items[0] = batch(1020, (1020, 2052))
                elif bad == 'mask':
                    items[0].loss_mask[0, -1] = 1
            try:
                agree_staged_batches(items, group=dist.group.WORLD, device='cpu')
            except RuntimeError:
                pass
            else:
                raise AssertionError('every rank must reject bad pack on rank 15')
        good = [batch(2051, (2051, 1021)), batch(2556, (1101, 843, 612, 516))]
        assert len(check_staged_batches(good)) == 2
        counts = agree_staged_batches(good, group=dist.group.WORLD, device='cpu')
        assert len(counts) == 2 and len(counts[0].qsa) == 13
        counts4 = agree_staged_batches(good * 2, group=dist.group.WORLD, device='cpu', accumulation=4)
        assert len(counts4) == 4 and counts4[:2] == counts4[2:]

        class Loader:
            def __init__(self, items):
                self._closed = False
                self.dp_size, self.dp_rank = 16, rank
                self.variant, self.physical, self.grad_accumulation = 'B', 3072, 2
                self.iteration, self.pending, self.items = 0, [], items
            def __next__(self):
                item = self.items[len(self.pending)]
                self.pending.append(object())
                return item
            def abort(self):
                self._closed = True
                self.pending.clear()

        for case in ('ready', 'cursor', 'short', 'flag'):
            items = [batch(2051, (2051, 1021)), batch(2556, (1101, 843, 612, 516))]
            loader = Loader(items)
            session = NoSaveReplaySession(loader, dp_group=dist.group.WORLD)
            session.begin_update()
            mode = base
            if rank == 15 and case == 'cursor':
                session.buffer.cursor = 1
            if rank == 15 and case == 'short':
                session.buffer.batches[1].segment_lengths = (2052, 1020)
                session.buffer.batches[1].lengths.physical = 2052
            if rank == 15 and case == 'flag':
                mode = replace(base, packed_shortcut=True)
            try:
                preflight_no_save_update(session, mode, device='cpu')
            except RuntimeError:
                if case == 'ready' or not session._closed or not loader._closed:
                    raise AssertionError('invalid admission or missing abort')
            else:
                if case != 'ready' or session._closed:
                    raise AssertionError('every rank must reject and abort the failed session')
                session.abort()

        class ValidObserver:
            def observe(self):
                return base
        with patch('qwen_sft.megatron.flash_next.three_k_qsa_model_observer.ThreeKQSAModelObserver',
                   side_effect=(ValueError('local model error') if rank == 15 else lambda *args: ValidObserver())):
            try:
                create_world16_model_observer(object(), object(), device='cpu')
            except RuntimeError:
                pass
            else:
                raise AssertionError('rank15 constructor failure must reject WORLD')
        with patch('qwen_sft.megatron.flash_next.three_k_qsa_model_observer.ThreeKQSAModelObserver',
                   side_effect=lambda *args: ValidObserver()):
            assert isinstance(create_world16_model_observer(object(), object(), device='cpu'), ValidObserver)

        class Observer:
            def observe(self):
                if rank == 15:
                    raise ValueError('local model drift')
                return base
        session = SimpleNamespace(_closed=False)
        def abort():
            session._closed = True
        session.abort = abort
        try:
            preflight_observed_model(session, Observer(), device='cpu')
        except RuntimeError:
            assert session._closed
        else:
            raise AssertionError('local observer drift must reject WORLD')
        items = [batch(2051, (2051, 1021)), batch(2556, (1101, 843, 612, 516))]
        loader = Loader(items)
        session = NoSaveReplaySession(loader, dp_group=dist.group.WORLD)
        session.begin_update()
        try:
            preflight_observed_update(session, Observer(), device='cpu')
        except RuntimeError:
            assert session._closed and loader._closed
        else:
            raise AssertionError('local observer error must reject WORLD and abort')
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    mp.start_processes(run_rank, args=(port,), nprocs=16, join=True, start_method='fork')
    print('PASS synthetic Gloo WORLD16: default/opt-in, mismatch, invalid geometry, '
          '2051 accepted, 2052 document/padding and padding mask rejected on all ranks')


if __name__ == '__main__':
    main()
