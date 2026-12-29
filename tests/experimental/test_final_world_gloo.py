"""CPU/Gloo collective test of the actual final gate; no GPU or launcher.

Two processes emulate two nodes with local_world_size=1. In all failure cases
the failed or vanished rank must prevent either node from writing a marker.
"""
import json
import os
from pathlib import Path
import tempfile
from datetime import timedelta
from types import SimpleNamespace

import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.exit_gate import FinalLatch, finish_world

RUN_ID = '1234567890abcdef1234567890abcdef'


def worker(rank, root, case):
    root = Path(root)
    os.environ.update(LOCAL_RANK='0', LOCAL_WORLD_SIZE='1', CUDA_VISIBLE_DEVICES='')
    dist.init_process_group('gloo', init_method=f'file://{root / "rdzv"}', rank=rank,
                            world_size=2, timeout=timedelta(seconds=8))
    import qwen_sft.megatron.flash_next.exit_gate as gate
    gate.socket.gethostname = lambda: f'node-{rank}'
    dist.barrier()
    if case == 'disappear' and rank == 1:
        os._exit(23)
    def op(*args, **kwargs): return None
    loader = SimpleNamespace(iteration=3, pending=(), dp_size=2, dp_rank=rank, commit_update=op)
    buffer = SimpleNamespace(loader=loader, batches=(), global_counts=None, begin_update=op)
    owner = SimpleNamespace(poisoned=False, pending_global_commit=False, step=op)
    cb = SimpleNamespace(runtime=SimpleNamespace(loader=loader, update_buffer=buffer),
        _diagnostic_final_update={'iteration': 3, 'skipped': False, 'loss': 1., 'grad_norm': 2.},
        _cpu_optimizer_audit=SimpleNamespace(owners=[owner], before=None))
    context = SimpleNamespace(model=[SimpleNamespace(forward=op)],
        optimizer=SimpleNamespace(step=op), train_state=SimpleNamespace(iteration=3))
    autograd = SimpleNamespace(backward=op, grad=op)
    if rank == 1 and case == 'skip': cb._diagnostic_final_update['skipped'] = True
    if rank == 1 and case == 'nan': cb._diagnostic_final_update['loss'] = float('nan')
    if rank == 1 and case == 'pending': loader.pending = (1,)
    latch = FinalLatch()
    try:
        result = finish_world(context=context, callback=cb, run_id=RUN_ID, stop_step=3,
            distributed=dist, autograd=autograd, latch=latch, output=root / f'node{rank}', world=2, local_world=1)
        if case != 'success': raise AssertionError('failure case was admitted')
        if result['phase'] != 'ALL_RANKS_FINAL_LATCHED': raise AssertionError('wrong phase')
        status = 'success'
    except Exception as exc:
        if case == 'success': raise
        status = f'rejected:{type(exc).__name__}'
    finally:
        latch.restore_for_test()
        dist.destroy_process_group()
    (root / f'status{rank}.json').write_text(json.dumps({'status': status}))


if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', GLOO_SOCKET_IFNAME='lo')
    context = mp.get_context('spawn')
    for case in ('success', 'skip', 'nan', 'pending', 'disappear'):
        with tempfile.TemporaryDirectory(prefix=f'final-gloo-{case}-', dir='/tmp') as name:
            root = Path(name)
            for rank in (0, 1): (root / f'node{rank}').mkdir()
            processes = [context.Process(target=worker, args=(rank, root, case)) for rank in (0, 1)]
            for proc in processes: proc.start()
            try:
                for proc in processes: proc.join(25)
                if any(proc.is_alive() for proc in processes): raise AssertionError('test rank hung')
                if case == 'disappear':
                    if [p.exitcode for p in processes] != [0, 23]: raise AssertionError('exit mismatch')
                elif any(p.exitcode != 0 for p in processes):
                    raise AssertionError('unexpected rank exit')
                markers = [(root / f'node{rank}' / 'exit_phase_world16.json').exists() for rank in (0, 1)]
                if markers != ([True, True] if case == 'success' else [False, False]):
                    raise AssertionError(f'unsafe marker result: {markers}')
                print(f'WORLD2_GLOO_{case.upper()}_PASS', flush=True)
            finally:
                for proc in processes:
                    if proc.is_alive(): proc.terminate()
                    proc.join(5)
