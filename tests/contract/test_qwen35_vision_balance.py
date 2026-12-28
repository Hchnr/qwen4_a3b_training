from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.compile import compile_model
from qwen_sft.megatron.vision_balance import balanced_vision_forward, image_destinations
from qwen_sft.megatron.vision_grid import copy_vision_grid


class SmallVision(torch.nn.Module):
    """Independent full-image mixing, then 2x2 patch merging and a deepstack feature."""

    def __init__(self):
        super().__init__()
        self.patch_embed = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)])
        self.merger = torch.nn.Linear(2, 3, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.patch_embed.weight.copy_(torch.eye(2) * 2)
            self.decoder.layers[0].weight.copy_(torch.eye(2) * 3)
            self.merger.weight.copy_(torch.tensor([[1., 2.], [-2., 1.], [3., -1.]]))
        self.grids = None

    def forward(self, hidden_states, grid_thw):
        self.grids = grid_thw.tolist()
        if self.grids:
            sizes = [t * h * w for t, h, w in self.grids]
        else:
            # Like the native dummy, execute all parameterized units exactly once.
            sizes = [4]
            hidden_states = self.patch_embed.weight.new_zeros(4, 2)
        patches = self.decoder.layers[0](self.patch_embed(hidden_states))
        pooled = torch.cat([(im + im.mean(0)).reshape(-1, 4, 2).sum(1) for im in patches.split(sizes)])
        y = self.merger(pooled)
        if not self.grids:
            y = y[:0] + y.sum() * 0
        return y, [y[:, :1] * 3]


def _rank_test(rank, size, rendezvous, compile_units):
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
        native = SmallVision()
        balanced = deepcopy(native)
        balanced.forward = partial(balanced_vision_forward, balanced.forward, group, group, 2)
        if compile_units:
            # Keep Dynamo's actual static graph capture on CPU, with a graph
            # backend that avoids launching eight concurrent Inductor compilers.
            stage = SimpleNamespace(vision_model=balanced, language_model=torch.nn.Identity())
            compile_module = torch.nn.Module.compile

            def capture(module, *, dynamic, fullgraph, **kwargs):
                assert not dynamic and not fullgraph
                compile_module(module, backend="eager", dynamic=False, fullgraph=False)

            with patch.object(torch.nn.Module, "compile", capture):
                compile_model([stage], dynamic=False, vision=True, vision_units=True)
            assert balanced._compiled_call_impl is None
            assert all(unit._compiled_call_impl is not None
                       for unit in (balanced.patch_embed, *balanced.decoder.layers, balanced.merger))

        # These collectives sit at the encoder boundary and must be eager on
        # every rank, including the native dummy on the empty rank.
        gather, exchange = dist.all_gather_object, dist.all_to_all_single
        calls = []

        def observe(fn, *args, **kwargs):
            assert not torch.compiler.is_compiling()
            calls.append(fn.__name__)
            return fn(*args, **kwargs)

        for empty in (False, True):
            local = [] if empty and rank == 2 else grid_list[rank]
            grid = copy_vision_grid(torch.tensor(local, dtype=torch.long).reshape(-1, 3), "cpu")
            rows = sum(t * h * w for t, h, w in local)
            pixels = torch.arange(2 * rows, dtype=torch.float64).reshape(rows, 2) + 100 * rank if rows else None
            expected, expected_deep = native(pixels, grid)
            calls.clear()
            with patch.object(dist, "all_gather_object", partial(observe, gather)), patch.object(
                dist, "all_to_all_single", partial(observe, exchange),
            ):
                actual, actual_deep = balanced(hidden_states=pixels, grid_thw=grid)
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
            with patch.object(dist, "all_to_all_single", partial(observe, exchange)):
                torch.autograd.backward((actual, actual_deep[0]), (dy, aux))
            assert calls == ["all_gather_object"] + ([] if empty else ["all_to_all_single"] * 3)
            torch.autograd.backward((expected, expected_deep[0]), (dy, aux))
            for a, b in zip(native.parameters(), balanced.parameters(), strict=True):
                for weight in (a, b):
                    dist.all_reduce(weight.grad, group=group)
                assert torch.equal(a.grad, b.grad) and a.grad.abs().max() > 0
            native.zero_grad(set_to_none=True)
            balanced.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size,compile_units", [(3, False), (8, True)])
def test_gloo_reassigns_whole_images_and_returns_gradients_in_owner_order(tmp_path: Path, size, compile_units):
    uri = (tmp_path / "gloo-rendezvous").as_uri()
    mp.start_processes(_rank_test, args=(size, uri, compile_units), nprocs=size, start_method="fork")
