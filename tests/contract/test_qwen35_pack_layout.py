from datetime import timedelta
from math import gcd
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.data.loader import Fetched, TransactionalLoader
from qwen_sft.data.pack_layout import FixedPackLayout, group_visual_packs
from qwen_sft.data.schedule import SourceSchedule
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import SequenceLengths


def _loader(rank, world, ga):
    def fetch(c):
        value = rank * 10 + c.source + 1
        return Fetched(value, str(value), 0, {}, token_count=1)

    def collate(samples):
        values = torch.tensor([s.batch for s in samples]).reshape(1, -1)
        # Different owners/source phases have different numbers of images, so
        # routing exercises real variable tensor shapes as well as values.
        num_images = 1 + int(values[0, 0]) % 5
        grid = torch.tensor([[1, 2, 2 * (rank + 1)] for _ in range(num_images)])
        mask = values % 3 != 0
        labels = values + 3
        token_count = int(mask.sum())
        trace = {
            "input_ids_hash": str(values.tolist()),
            "labels_hash": str(labels.tolist()),
            "mask_hash": str(mask.tolist()),
            "pixels_hash": str(grid.tolist()),
            "segment_lengths": (len(samples),),
            "grid": grid.tolist(),
            "supervised_tokens": token_count,
        }
        batch = TokenBatch(
            values,
            labels,
            mask,
            grid.float(),
            grid,
            SequenceLengths(0, token_count, len(grid), len(samples)),
            (len(samples),),
            values.unsqueeze(0),
        )
        return batch, trace

    return TransactionalLoader(
        SourceSchedule([1, 1, 1], mode="fixed", fixed_sources=(0, 1, 2)),
        [[(i, 1) for i in range(world)] for _ in range(3)],
        fetch,
        dp_rank=rank,
        dp_size=world,
        grad_accumulation=ga,
        fingerprints={"test": "original"},
        pack_token_budget=5,
        collate=collate,
    )


class _Telemetry:
    enabled = True

    def reduce_stats(self, values):
        t = torch.tensor(values, dtype=torch.float64)
        dist.all_reduce(t)
        return t.tolist()


def _run(rank, world, rendezvous, ga):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60)
    )
    try:
        original, transport = _loader(rank, world, ga), _loader(rank, world, ga)

        def new_layout(loader):
            loader.pack_layout = FixedPackLayout(dist.group.WORLD, 3)

        new_layout(transport)
        for step in range(1, 10):
            reference = [next(original) for _ in range(ga)]
            reordered = [next(transport) for _ in range(ga)]
            # Distinct contents of every transported tensor (including positions) must follow the same route.
            all_ids = [None] * world
            dist.all_gather_object(
                all_ids, [[t.tolist() for t in batch.as_dict().values()] for batch in reference]
            )
            for mb, batch in enumerate(reordered):
                owner, slot = transport.pack_layout.layout.routes[mb][rank]
                assert [t.tolist() for t in batch.as_dict().values()] == all_ids[owner][slot]

            def losses(batch):
                frac = (batch.input_ids.float() * 0.125 - batch.labels.float()).square()
                return (float(frac.masked_select(batch.loss_mask).sum()), int(batch.loss_mask.sum()))

            reports, counts = transport.pack_layout.route_loss(
                [losses(q) for q in reordered],
                _Telemetry() if step % 2 else None,
                {"physical": 5 * ga} if step % 2 else None,
            )
            assert reports == [losses(q) for q in reference]
            if counts is not None:
                assert counts["physical"] == 5 * ga * world
            # Native DP gradients use the sum of supervised losses and the global number of supervised tokens.
            gx = []
            for batches in [reference, reordered]:
                w = torch.tensor(0.125, dtype=torch.float64, requires_grad=True)
                local_loss = sum(((w * b.input_ids - b.labels).square() * b.loss_mask).sum() for b in batches)
                local_loss.backward()
                gradient = torch.tensor(
                    [w.grad.item(), sum(int(b.loss_mask.sum()) for b in batches)], dtype=torch.float64
                )
                dist.all_reduce(gradient)
                gx.append(gradient[0] / gradient[1])
            torch.testing.assert_close(gx[0], gx[1], atol=0, rtol=0)
            assert [a.to_record() for a in original.commit_update(step)] == [
                a.to_record() for a in transport.commit_update(step)
            ]
            assert original.save_state() == transport.save_state()
            if step == 5:
                saved = transport.save_state()
                transport.close()
                transport = _loader(rank, world, ga)
                new_layout(transport)
                transport.restore_state(saved)
            if step in (4, 9):
                assert len(transport.pack_layout.layouts) == 3 // gcd(5 * ga, 3)
        original.close()
        transport.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("ga", [2, 3, 4])
def test_fixed_layout_gloo_resume_and_original_ce(tmp_path, ga):
    mp.spawn(_run, args=(8, Path(tmp_path / "rendezvous").as_uri(), ga), nprocs=8)


def test_known_16k_skew():
    costs = [[17520] * 4 for _ in range(8)]
    costs[4] = [20440] * 4
    costs[6] = [28240, 27240] * 2
    routes = group_visual_packs(costs)
    assert sorted(pair for row in routes for pair in row) == [(r, s) for r in range(8) for s in range(4)]
    assert sum(max(costs[r][s] for r, s in row) for row in routes) == 80800
    assert sum(r != owner for row in routes for r, (owner, s) in enumerate(row)) == 12
