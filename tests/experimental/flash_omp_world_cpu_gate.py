"""Two-rank Gloo identity and bounded-AdamW failure propagation diagnostic.

Synthetic CPU shards only; this is not Megatron FSDP, CUDA, or a WORLD16 run.
"""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from qwen_sft.megatron.flash_next.memory_diagnostic import verify_local_diagnostic_world


class Shard(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_test_grad', None)

    @grad.setter
    def grad(self, value):
        self._test_grad = value


def require_world_failure(action, needle):
    try:
        action()
    except RuntimeError as exc:
        if needle not in str(exc):
            raise
    else:
        raise AssertionError(f'expected WORLD error containing {needle!r}')


def main():
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    root = Path(os.environ['FLASH_OMP_GATE_ROOT'])
    try:
        identity = dict(init=root/'init', proof=root/'proof', output=root/'out')
        assert verify_local_diagnostic_world([], snapshot={'flash_diagnostic_omp_threads': 2}, **identity) == []
        require_world_failure(lambda: verify_local_diagnostic_world([], snapshot={
            'flash_diagnostic_omp_threads': 2 if rank == 0 else 8}, **identity), 'differ across WORLD')
        require_world_failure(lambda: verify_local_diagnostic_world([], snapshot={
            'flash_diagnostic_omp_threads': 8 if rank == 0 else 16}, **identity), 'differ across WORLD')
        for mode in ('actual_mismatch', 'environment_mismatch'):
            os.environ['QWEN_FLASH_DIAGNOSTIC_OMP_THREADS'] = '2'
            os.environ['OMP_NUM_THREADS'] = '2' if mode != 'environment_mismatch' or rank == 0 else '8'
            torch.set_num_threads(1 if mode == 'actual_mismatch' and rank == 1 else 2)
            parameter = Shard(torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16))
            parameter.grad = torch.ones(4, dtype=torch.float32)
            before = parameter.detach().clone()
            opt = BucketedCPUShardAdamW([parameter], lr=.01, weight_decay=.1, betas=(.9,.95),
                                       eps=1e-8, bucket_bytes=16, synchronize_preflight=True)
            require_world_failure(opt.step, 'preflight failed across WORLD')
            assert torch.equal(parameter.detach(), before) and not opt.state and not opt.poisoned
        for threads in (2, 8, 16):
            os.environ['QWEN_FLASH_DIAGNOSTIC_OMP_THREADS'] = str(threads)
            os.environ['OMP_NUM_THREADS'] = str(threads)
            torch.set_num_threads(threads)
            parameter = Shard(torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16))
            parameter.grad = torch.ones(4, dtype=torch.float32)
            events = []
            opt = BucketedCPUShardAdamW([parameter], lr=.01, weight_decay=.1, betas=(.9,.95),
                                       eps=1e-8, bucket_bytes=16, synchronize_preflight=True,
                                       progress=events.append)
            opt.step()
            assert opt.pending_global_commit and not opt.poisoned and opt.state[parameter]['step'].item() == 1
            recorded = [e for e in events if e['phase'] == 'bucket_updates_start']
            assert len(recorded) == 1 and recorded[0]['diagnostic_omp_requested'] == threads
            assert recorded[0]['diagnostic_omp_actual'] == torch.get_num_threads() == threads
            opt.confirm_global_commit()
            assert not opt.pending_global_commit
        (root/f'rank{rank}.json').write_text(json.dumps({'rank':rank,'identity_match':'PASS',
            'identity_mismatch_world':'PASS','actual_mismatch_world':'PASS',
            'environment_mismatch_world':'PASS','valid_update':'PASS', 'recorded_thread_counts':[2,8,16],
            'limitations':['two CPU/Gloo ranks, synthetic shards, not FSDP or WORLD16']})+'\n')
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
