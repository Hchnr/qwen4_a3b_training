import json
import os
from pathlib import Path
import subprocess
import sys


def test_two_rank_stage_profile_with_real_gloo(tmp_path):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
           'QWEN_FLASH_STAGE_PROFILE_DIR': str(tmp_path), 'QWEN_FLASH_STAGE_PROFILE_WINDOW': '1:2'}
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve())], check=True, timeout=120, env=env)
    tool = Path(__file__).resolve().parents[2] / 'tools/flash_next_stage_profile_summary.py'
    result = subprocess.run([sys.executable, str(tool), '--world-size', '2', '--ga', '2',
                             '--first', '1', '--last', '2', *map(str, sorted(tmp_path.glob('*.jsonl')))],
                            check=True, capture_output=True, text=True)
    out = json.loads(result.stdout)
    assert out['metrics']['fetch_ms']['rank_steps']['n'] == 4


def run_rank():
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from qwen_sft.data.loader import Fetched, TransactionalLoader
    from qwen_sft.data.schedule import SourceSchedule
    from qwen_sft.megatron.flash_next.update_batch import LossCounts, UpdateBatchBuffer

    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        def fetch(candidate):
            b = SimpleNamespace(input_ids=torch.zeros((1, 5), dtype=torch.long),
                loss_mask=torch.tensor([[0, 1, 1, rank, 0]], dtype=torch.float32),
                lengths=SimpleNamespace(physical=4), segment_lengths=(4, 1),
                pixel_values=torch.ones((4, 8)), image_grid_thw=torch.tensor([[1, 2, 2]]))
            return Fetched(b, str(candidate.global_id), 0, {})
        loader = TransactionalLoader(SourceSchedule([1], seed=7), [[(i * 10, 10) for i in range(8)]], fetch,
            dp_rank=rank, dp_size=2, grad_accumulation=2, fingerprints={'test': 'v1'})
        queue = UpdateBatchBuffer(loader, accumulation=2, dp_group=dist.group.WORLD,
                                  reduction_device='cpu', trunk_qsa_layers=2)
        for step in range(1, 3):
            assert queue.begin_update() == LossCounts(10, 10, (4, 4, 0))
            next(queue); next(queue)
            loader.commit_update(step)
            queue.finish_update()
        loader.close()
        queue._stage_profile.close()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_rank()
