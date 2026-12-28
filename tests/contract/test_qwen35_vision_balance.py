from copy import deepcopy
from functools import partial
from math import prod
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
    mp.spawn(_rank_test, args=(size, uri, compile_units), nprocs=size)


def _spill_rank_test(rank, size, uri):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=size)
    # Distinct from WORLD so an implicit default group also fails the contract.
    group = dist.new_group(backend="gloo")
    try:
        if size == 2:
            workloads = [[[1, 2, 4, 2, 1], [1]], [[1], [1, 2, 4, 2, 1]]]
        else:
            # Multiple overflowing senders, unequal outgoing sizes, and both
            # lower- and higher-numbered receivers around each source's self rows.
            workloads = [[[1, 3, 5, 2, 1], [1, 2, 3], [2], [1, 1], [4, 3, 1, 5, 1], [2], [2, 2], [1]]]
        workloads.extend([[[1]] * size, [[]] + [[2]] * (size - 1)])
        for case, workload in enumerate(workloads):
            grids = [[[1, 2, 2 * n] for n in lengths] for lengths in workload]
            native = SmallVision()
            balanced = deepcopy(native)
            local = grids[rank]
            grid = copy_vision_grid(torch.tensor(local, dtype=torch.long).reshape(-1, 3), "cpu")
            rows = sum(map(prod, local))
            pixels = torch.arange(rows * 2, dtype=torch.float64).reshape(rows, 2) + rank * 100 + 1 if rows else None
            assign = image_destinations(grids) if all(grids) else None
            active = case < len(workloads) - 2
            assert (assign is not None) == active
            expected_grid = local
            payloads = []
            if active:
                expected_grid = [shape for src, source in enumerate(grids)
                                 for shape, dst in zip(source, assign[src], strict=True) if dst == rank]
                sent = [0] * size
                received = [0] * size
                for src, (source, targets) in enumerate(zip(grids, assign, strict=True)):
                    for shape, dst in zip(source, targets, strict=True):
                        if src != dst:
                            sent[src] += prod(shape)
                            received[dst] += prod(shape)
                assert 0 in sent and max(sent) > 0
                if size == 8:
                    assert len(set(sent)) >= 3 and len(set(received)) >= 3
                payloads = [(max(sent), sent[rank], 2), (max(received) // 4, received[rank] // 4, 4),
                            (max(sent) // 4, sent[rank] // 4, 4)]
            expected, expected_deep = native(pixels, grid)
            dy = torch.arange(expected.numel(), dtype=torch.float64).reshape_as(expected).flip([0, 1]) + rank + 1
            daux = torch.arange(expected.shape[0], dtype=torch.float64).flip([0]).unsqueeze(1) * 5 - rank - 2
            torch.autograd.backward((expected, expected_deep[0]), (dy, daux))

            gather = dist.all_gather_into_tensor
            object_gather = dist.all_gather_object
            observed = []

            def observe(output, payload, **kwargs):
                assert kwargs["group"] is group and not torch.compiler.is_compiling()
                capacity, valid, width = payloads[len(observed)]
                assert payload.shape == (capacity, width) and output.shape == (size * capacity, width)
                assert payload[valid:].count_nonzero() == 0
                observed.append(valid)
                return gather(output, payload, **kwargs)

            with (patch.object(dist, "all_gather_into_tensor", observe),
                  patch.object(dist, "all_gather_object", wraps=object_gather) as metadata,
                  patch.object(dist, "all_to_all_single", side_effect=AssertionError("unexpected all-to-all"))):
                actual, deep = balanced_vision_forward(balanced, group, group, 2, pixels, grid, spill_all_gather=True)
                assert metadata.call_count == 1 and metadata.call_args.kwargs["group"] is group
                assert len(observed) == (2 if active else 0)
                assert balanced.grids == expected_grid
                assert torch.equal(actual, expected) and len(deep) == 1 and torch.equal(deep[0], expected_deep[0])
                torch.autograd.backward((actual, deep[0]), (dy, daux))
                assert len(observed) == (3 if active else 0)
            for a, b in zip(native.parameters(), balanced.parameters(), strict=True):
                dist.all_reduce(a.grad, group=group)
                dist.all_reduce(b.grad, group=group)
                assert torch.equal(a.grad, b.grad) and a.grad.abs().max() > 0
            if case == 0:
                reference = SmallVision().bfloat16()
                candidate = deepcopy(reference)
                outputs = []
                for encoder, spill in ((reference, False), (candidate, True)):
                    y, aux = balanced_vision_forward(encoder, group, group, 2, pixels.bfloat16(), grid,
                                                     spill_all_gather=spill)
                    assert y.dtype == aux[0].dtype == torch.bfloat16
                    torch.autograd.backward((y, aux[0]), (dy.bfloat16(), daux.bfloat16()))
                    outputs.append((y, aux[0], *(weight.grad for weight in encoder.parameters())))
                assert all(torch.equal(a, b) for a, b in zip(*outputs, strict=True))
    finally:
        dist.destroy_process_group(group)
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [2, 8])
def test_gloo_spill_all_gather_preserves_native_vision_and_gradients(tmp_path, size):
    uri = (tmp_path / "spill-pg").as_uri()
    mp.start_processes(_spill_rank_test, args=(size, uri), nprocs=size, start_method="fork")
