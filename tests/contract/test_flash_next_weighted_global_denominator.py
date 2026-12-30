"""Synthetic weighted/packing GA4 contract; contains no user data or GPU work."""
import os
from pathlib import Path
import subprocess
import sys


def _distributed_env():
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    for name in tuple(env):
        if name.startswith(('PET_', 'TORCHELASTIC_')) or name in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK', 'ROLE_RANK',
            'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(name, None)
    return env


def test_weighted_packing_global_counts_and_cursor_replay():
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                    '--nproc-per-node=2', str(Path(__file__).resolve())],
                   check=True, timeout=120, env=_distributed_env())


def test_missing_rank_cannot_report_success():
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                             '--nproc-per-node=2', str(Path(__file__).resolve()), 'missing'],
                            timeout=60, env=_distributed_env(), capture_output=True, text=True)
    assert result.returncode != 0
    assert 'AUDIT_UNEXPECTED_PASS' not in result.stdout


def run_rank():
    import importlib.util
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from qwen_sft.data.loader import Fetched, TransactionalLoader
    from qwen_sft.data.schedule import SourceSchedule
    from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer

    path = Path(__file__).resolve().parents[2] / 'tools/flash_next_weighted_data_audit.py'
    spec = importlib.util.spec_from_file_location('weighted_data_audit', path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    torch.set_num_threads(1)
    dist.init_process_group('gloo')
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2

    def make_loader():
        def fetch(candidate):
            length = 4 + (candidate.index + candidate.source + rank) % 4
            # Synthetic input, with per-document supervised token pattern.
            mask = [0] + [int((candidate.source + i + rank) % 3 != 0) for i in range(1, length)]
            key = f'{candidate.source}:{candidate.index}:{candidate.epoch}'
            return Fetched((length, mask), key, 0, {}, token_count=length)

        def collate(samples):
            segments = [item.batch[0] for item in samples]
            masks = [value for item in samples for value in item.batch[1]]
            real = len(masks)
            if real < 14:
                segments.append(14 - real)
                masks.extend([0] * (14 - real))
            b = SimpleNamespace(input_ids=torch.zeros((1, 14), dtype=torch.long),
                                labels=torch.zeros((1, 14), dtype=torch.long),
                                loss_mask=torch.tensor([masks], dtype=torch.float32),
                                lengths=SimpleNamespace(physical=real), segment_lengths=tuple(segments),
                                pixel_values=torch.ones((4, 8)), image_grid_thw=torch.tensor([[1, 2, 2]]))
            return b, {}

        ratios = [1 + (i % 5) for i in range(58)]
        spans = [[(i * 100, 100) for i in range(8)] for _ in ratios]
        return TransactionalLoader(SourceSchedule(ratios, seed=42, mode='weighted'), spans, fetch,
                                   dp_rank=rank, dp_size=world, grad_accumulation=4,
                                   fingerprints={'data': 'synthetic-weighted-v1'},
                                   pack_token_budget=14, collate=collate)

    def consume(buffer, loader, iteration):
        actual = buffer.begin_update()
        expected = torch.zeros(15, dtype=torch.int64)
        signatures = []
        for _ in range(4):
            batch = next(buffer)
            mask = batch.loss_mask[0].tolist()
            real = batch.lengths.physical
            cursor = 0
            local_ce = sum(int(v) for v in mask[:real])
            local_mtp = local_qsa = local_mtp_qsa = 0
            for length in batch.segment_lengths:
                if cursor + length <= real:
                    local_mtp += sum(int(v) for v in mask[cursor + 1:cursor + length])
                    local_qsa += max(0, length - 3)
                    local_mtp_qsa += max(0, length - 4)
                cursor += length
            expected += torch.tensor([local_ce, local_mtp, *([local_qsa] * 12), local_mtp_qsa])
            pending = loader.pending[-1]
            signatures.append((tuple(mask), batch.segment_lengths,
                               tuple((x.candidate.source, x.key) for x in pending.samples)))
        dist.all_reduce(expected, op=dist.ReduceOp.SUM)
        assert [actual.ce, actual.mtp, *actual.qsa] == expected.tolist()
        loader.commit_update(iteration)
        buffer.finish_update()
        return signatures

    try:
        first = make_loader()
        buffer = UpdateBatchBuffer(first, accumulation=4, dp_group=dist.group.WORLD, reduction_device='cpu')
        consume(buffer, first, 1)
        saved = first.save_state()
        baseline = consume(buffer, first, 2)
        end_state = first.save_state()
        first.close()
        restored = make_loader()
        restored.restore_state(saved)
        replay = UpdateBatchBuffer(restored, accumulation=4, dp_group=dist.group.WORLD, reduction_device='cpu')
        assert consume(replay, restored, 2) == baseline
        assert restored.save_state() == end_state
        restored.close()
        first, second = audit.audit(make_loader, 4, dist.group.WORLD)
        assert len(first[0]) == len(second[0]) == 4
        assert len(first[3]) == len(second[3]) == 15
        try:
            audit._all_ok(rank == 0, dist.group.WORLD)
            raise AssertionError('a failed rank must fail every rank')
        except RuntimeError:
            pass
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'missing':
        from datetime import timedelta
        import torch
        import torch.distributed as dist
        dist.init_process_group('gloo', timeout=timedelta(seconds=10))
        if dist.get_rank() == 1:
            os._exit(7)
        dist.all_reduce(torch.tensor([0]))
        print('AUDIT_UNEXPECTED_PASS', flush=True)
    else:
        run_rank()
