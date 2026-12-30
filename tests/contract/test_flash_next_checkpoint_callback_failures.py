"""WORLD callback failures propagate without publishing a new completion marker."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
def test_checkpoint_callback_world_failure_contract(tmp_path):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('RANK', 'WORLD', 'LOCAL', 'MASTER', 'GROUP', 'ROLE', 'TORCHELASTIC_'))}
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                    '--nproc-per-node=2', str(Path(__file__).resolve()), str(tmp_path)],
                   check=True, timeout=90, env=env)


def run_worker(root):
    from datetime import timedelta
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from qwen_sft.megatron import callbacks

    dist.init_process_group('gloo', timeout=timedelta(seconds=20))
    rank = dist.get_rank()
    try:
        root = Path(root)
        for case in ('success', 'bad_cursor', 'missing_trace', 'publish_failure', 'existing_marker',
                     'dcp_valid', 'dcp_missing', 'dcp_truncated'):
            case_root = root / case
            if rank == 0:
                case_root.mkdir()
                if case == 'existing_marker':
                    (case_root / 'published').write_bytes(b'previous-generation')
            dist.barrier()
            model_dir = case_root / 'checkpoints' / 'iter_0000001'
            if case in ('dcp_valid', 'dcp_truncated'):
                dcp.save({'model': {'weight': torch.arange(8, dtype=torch.bfloat16)},
                          'optimizer': {'master': torch.arange(8, dtype=torch.float32),
                                        'step': torch.tensor(1.)}}, checkpoint_id=model_dir)
                dist.barrier()
                if rank == 0 and case == 'dcp_truncated':
                    shard = max(model_dir.glob('*.distcp'), key=lambda path: path.stat().st_size)
                    with shard.open('r+b') as stream:
                        stream.truncate(1)
                dist.barrier()
            elif case == 'dcp_missing':
                if rank == 0:
                    model_dir.mkdir(parents=True)
                    (model_dir / 'partial.distcp').write_bytes(b'partial')
                dist.barrier()
            trace = case_root / f'trace-{rank}.jsonl'
            if not (case == 'missing_trace' and rank == 1):
                trace.write_text('{}\n')
            def state():
                return {'iteration': 0 if rank == 1 and case in ('bad_cursor', 'existing_marker') else 1}
            callback = callbacks.ActionTrainCallback.__new__(callbacks.ActionTrainCallback)
            callback.memory_diagnostic = False
            callback.runtime = SimpleNamespace(loader=SimpleNamespace(save_state=state, dp_size=2))
            if case.startswith('dcp_'):
                callback.runtime.update_buffer = SimpleNamespace(save_state=state)
            callback._frozen_engram = None
            callback.trace = trace
            callback.router_trace = None
            callback.out = case_root
            previous = callbacks.publish_completion
            def publish(*_args, **_kwargs):
                if case == 'publish_failure':
                    raise OSError('injected publish failure')
                (case_root / 'published').write_bytes(b'new-generation')
            callbacks.publish_completion = publish
            try:
                if case in ('success', 'dcp_valid'):
                    callback.on_checkpoint_saved(SimpleNamespace(durable_iteration=1))
                else:
                    with pytest.raises(RuntimeError, match='Checkpoint .* failed across WORLD ranks'):
                        callback.on_checkpoint_saved(SimpleNamespace(durable_iteration=1))
            finally:
                callbacks.publish_completion = previous
            dist.barrier()
            if rank == 0:
                marker = case_root / 'published'
                if case in ('success', 'dcp_valid'):
                    assert marker.read_bytes() == b'new-generation'
                elif case == 'existing_marker':
                    assert marker.read_bytes() == b'previous-generation'
                else:
                    assert not marker.exists()
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_worker(sys.argv[1])
