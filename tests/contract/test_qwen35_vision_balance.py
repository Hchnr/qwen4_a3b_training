from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.vision_balance import balanced_vision_forward, image_destinations
from qwen_sft.megatron.vision_grid import copy_vision_grid


class SmallVision(torch.nn.Module):
    """Independent full-image mixing, then 2x2 patch merging and a deepstack feature."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[1., -2., 3.], [2., 1., -1.]], dtype=torch.float64))
        self.grids = None

    def forward(self, hidden_states, grid_thw):
        self.grids = grid_thw.tolist()
        if not self.grids:
            # Model's real dummy branch still connects the weights to the graph.
            y = self.weight.sum().expand(0, 3)
            return y, [y[:, :1]]
        per_image = hidden_states.split([t * h * w for t, h, w in self.grids])
        pooled = torch.cat([(im + im.mean(0)).reshape(-1, 4, 2).sum(1) for im in per_image])
        y = pooled @ self.weight
        return y, [y[:, :1] * 3]


def _rank_test(rank, size, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=size)
    try:
        group = dist.group.WORLD
        grid_list = [
            [[1, 2, 2], [2, 2, 2], [1, 4, 4], [1, 2, 4], [1, 2, 2]],
            [[1, 2, 2], [1, 2, 2]],
            [[1, 2, 2]],
        ]
        heavy = 0
        if size == 8:
            heavy = 6
            heavy_grid = grid_list[0]
            grid_list = [[[1, 2, 2]] for _ in range(size)]
            grid_list[heavy] = heavy_grid
        owners = image_destinations(grid_list)
        assert owners is not None and len(set(owners[heavy])) >= 3
        for empty in (False, True):
            local = [] if empty and rank == 2 else grid_list[rank]
            grid = copy_vision_grid(torch.tensor(local, dtype=torch.long).reshape(-1, 3), "cpu")
            rows = sum(t * h * w for t, h, w in local)
            pixels = torch.arange(2 * rows, dtype=torch.float64).reshape(rows, 2) + 100 * rank if rows else None
            native, balanced = SmallVision(), SmallVision()
            expected, expected_deep = native(pixels, grid)
            actual, actual_deep = balanced_vision_forward(balanced, group, group, 2, pixels, grid)
            if empty:
                assert balanced.grids == local
            else:
                assert balanced.grids == [
                    shape for source, gs in enumerate(grid_list) for i, shape in enumerate(gs)
                    if owners[source][i] == rank
                ]
            assert torch.equal(actual, expected) and torch.equal(actual_deep[0], expected_deep[0])
            # Distinct gradients for each owner, merged token and output channel catch
            # backward exchanges that permute rows or lose a secondary feature.
            dy = 1 + rank + torch.arange(expected.numel(), dtype=torch.float64).reshape_as(expected)
            aux = dy.flip([0])[:, :1] * 2
            torch.autograd.backward((actual, actual_deep[0]), (dy, aux))
            torch.autograd.backward((expected, expected_deep[0]), (dy, aux))
            for weight in (native.weight, balanced.weight):
                dist.all_reduce(weight.grad, group=group)
            assert torch.equal(native.weight.grad, balanced.weight.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [3, 8])
def test_gloo_reassigns_whole_images_and_returns_gradients_in_owner_order(tmp_path: Path, size):
    uri = (tmp_path / "gloo-rendezvous").as_uri()
    mp.start_processes(_rank_test, args=(size, uri), nprocs=size, start_method="fork")
