"""WORLD16 fake update driving the real final gate, CPU/Gloo only."""
from datetime import timedelta
import copy
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch.distributed as dist

from qwen_sft.megatron.flash_next.exit_gate import FinalLatch, finish_world, wait_for_peer


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('fake gate requires all GPUs hidden')
    dist.init_process_group('gloo', timeout=timedelta(seconds=45))
    rank = dist.get_rank()
    local = int(os.environ['LOCAL_RANK'])
    output = Path(os.environ['FINAL_TEST_OUTPUT'])
    control = Path(os.environ['FINAL_TEST_CONTROL'])
    case = os.environ['FINAL_TEST_CASE']
    run_id = os.environ['QWEN_FLASH_FINAL_GATE_RUN_ID']
    def op(*args, **kwargs): return None
    loader = SimpleNamespace(iteration=60, pending=(), dp_size=16, dp_rank=rank, commit_update=op)
    buffer = SimpleNamespace(loader=loader, batches=(), global_counts=None, begin_update=op)
    owner = SimpleNamespace(poisoned=False, pending_global_commit=False, step=op)
    callback = SimpleNamespace(runtime=SimpleNamespace(loader=loader, update_buffer=buffer),
        _diagnostic_final_update={'iteration': 60, 'skipped': False, 'loss': 1., 'grad_norm': 2.},
        _cpu_optimizer_audit=SimpleNamespace(owners=[owner], before=None))
    context = SimpleNamespace(model=[SimpleNamespace(forward=op)],
        optimizer=SimpleNamespace(step=op), train_state=SimpleNamespace(iteration=60))
    autograd = SimpleNamespace(backward=op, grad=op)
    if rank == 15 and case == 'skip': callback._diagnostic_final_update['skipped'] = True
    if rank == 15 and case == 'nan': callback._diagnostic_final_update['loss'] = float('nan')
    if rank == 15 and case == 'pending': loader.pending = ('uncommitted',)
    if case == 'bad_marker' and local == 0:
        import qwen_sft.megatron.flash_next.exit_gate as gate
        publish = gate._publish
        def publish_wrong_identity(folder, record):
            altered = copy.deepcopy(record)
            altered['run_id'] = 'f' * 32
            publish(folder, altered)
        gate._publish = publish_wrong_identity
    dist.barrier()
    if rank == 15 and case == 'disappear': os._exit(23)
    latch = FinalLatch()
    try:
        finish_world(context=context, callback=callback, run_id=run_id, stop_step=60,
                     distributed=dist, autograd=autograd, latch=latch, output=output,
                     synchronize=lambda: None)
        for entry in (context.model[0].forward, context.optimizer.step, owner.step,
                      loader.commit_update, buffer.begin_update, autograd.backward):
            try: entry()
            except RuntimeError: pass
            else: raise AssertionError('final latch did not block training operation')
        wait_for_peer(output, run_id, timeout=20)
        dist.barrier()
        if local == 0: (control / 'simulate-observer-stale').touch()
        dist.barrier()
        time.sleep(3)  # Observer is alive but stops sampling only after authenticated final latch.
        dist.barrier()
    finally:
        latch.restore_for_test()
        dist.destroy_process_group()


if __name__ == '__main__': main()
