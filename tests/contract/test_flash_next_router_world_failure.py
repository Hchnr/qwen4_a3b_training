"""Router record errors must prevent cursor commit on every participating rank."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
def test_router_record_failure_is_shared_across_world():
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('RANK', 'WORLD', 'LOCAL', 'MASTER', 'GROUP', 'ROLE', 'TORCHELASTIC_'))}
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                    '--nproc-per-node=2', str(Path(__file__).resolve())],
                   check=True, timeout=90, env=env)


def run_worker():
    from datetime import timedelta
    from types import SimpleNamespace
    import torch.distributed as dist
    from qwen_sft.megatron.callbacks import _flash_router_record_world

    dist.init_process_group('gloo', timeout=timedelta(seconds=20))
    rank = dist.get_rank()
    try:
        for failure in (False, True):
            loader = SimpleNamespace(aborted=False)

            def abort():
                loader.aborted = True

            loader.abort = abort

            def router_record(_loader, iteration):
                if failure and rank == 1:
                    raise ValueError('injected invalid router output')
                return {'iteration': iteration, 'rank': rank}

            callback = SimpleNamespace(_router_record=router_record)
            if failure:
                with pytest.raises(RuntimeError, match='router audit failed across WORLD ranks'):
                    _flash_router_record_world(callback, loader, 1)
                assert loader.aborted
            else:
                assert _flash_router_record_world(callback, loader, 1) == {'iteration': 1, 'rank': rank}
                assert not loader.aborted
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_worker()
