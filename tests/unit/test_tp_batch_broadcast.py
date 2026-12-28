from dataclasses import replace
from datetime import timedelta

import pytest


def _run_rank(rank, address, alignment):
    import torch
    import torch.distributed as dist

    from qwen_sft.data.loader import Fetched, SkipCandidate, TransactionalLoader
    from qwen_sft.data.schedule import SourceSchedule
    from qwen_sft.megatron.batch_broadcast import TensorParallelBatchIterator
    from qwen_sft.sft.collate import TokenBatch, collate_microbatch
    from qwen_sft.sft.conversation import SequenceLengths

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=2, timeout=timedelta(seconds=30))

    def fetch(candidate):
        assert rank == 0
        if candidate.index % 5 == 0:
            raise SkipCandidate("unavailable_window")
        width = 2 + candidate.index % 3
        ids = torch.full((1, width), candidate.index, dtype=torch.long)
        batch = TokenBatch(
            ids, ids + 1, torch.ones_like(ids, dtype=torch.float32),
            torch.full((width, 3), candidate.index + 0.125), torch.ones((1, 3), dtype=torch.long),
            SequenceLengths(width - 1, 1, 0, width),
        )
        return Fetched(batch, str(candidate.index), 0, token_count=width)

    def pack(samples):
        batches = [sample.batch for sample in samples]
        batch = collate_microbatch(batches, padding_length=8, max_segment_length=4, pack_segment_alignment=alignment)
        positions = batch.input_ids.unsqueeze(0) + torch.arange(3).view(-1, 1, 1)
        return replace(batch, position_ids=positions), {"samples": len(batches)}

    def make_loader():
        return TransactionalLoader(
            SourceSchedule([1]), [[(0, 24)]], fetch, dp_rank=0, dp_size=1, grad_accumulation=2,
            fingerprints={"dataset": "test"}, max_candidate_skips=2, pack_token_budget=8,
            pack_segment_alignment=alignment, collate=pack,
        )

    try:
        loader = make_loader()
        iterator = TensorParallelBatchIterator(loader, dist.group.WORLD)
        for iteration in (1, 2):
            for _ in range(2):
                batch = next(iterator)
                assert batch.pixel_values.dtype == torch.bfloat16
                torch.testing.assert_close(
                    batch.position_ids, batch.input_ids.unsqueeze(0) + torch.arange(3).view(-1, 1, 1)
                )
                observed = (batch.input_ids.tolist(), batch.pixel_values.tolist(),
                            batch.segment_lengths, batch.logical_segment_lengths)
                assert bool(batch.logical_segment_lengths) == (alignment > 1)
                replicas = [None, None]
                dist.all_gather_object(replicas, observed)
                assert replicas[0] == replicas[1]
                assert sum(batch.segment_lengths) == 8
            records = loader.commit_update(iteration)
            state = iterator.save_state()
            replicated = [None, None]
            dist.all_gather_object(replicated, (state, records))
            assert replicated[0] == replicated[1]
            assert state["committed_global_id"] == iteration * 2 - 1
            loader.close()
            loader = make_loader()
            iterator = TensorParallelBatchIterator(loader, dist.group.WORLD)
            iterator.restore_state(state)
            assert iterator.save_state() == state
        loader.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("alignment", [1, 4])
def test_tensor_parallel_owner_broadcasts_packs_and_replays_transactional_state(tmp_path, alignment):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("requires Gloo")
    torch.multiprocessing.spawn(_run_rank, args=(f"file://{tmp_path / 'rendezvous'}", alignment), nprocs=2)
