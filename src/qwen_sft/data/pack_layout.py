"""Run whole fixed Action58 packs on different DP ranks without changing logical data ownership."""

from dataclasses import dataclass
from math import prod

import torch
import torch.distributed as dist

from qwen_sft.sft.collate import TokenBatch


def group_visual_packs(costs):
    """Minimize the sum of synchronous maxima while leaving one pack per owner in each group when possible."""
    world, ga = len(costs), len(costs[0])
    slots = sorted(
        ((rank, slot) for rank in range(world) for slot in range(ga)),
        key=lambda pair: (costs[pair[0]][pair[1]], pair[1], pair[0]),
    )
    routes = []
    for offset in range(0, len(slots), world):
        by_rank = [None] * world
        displaced = []
        for owner, slot in slots[offset : offset + world]:
            if by_rank[owner] is None:
                by_rank[owner] = (owner, slot)
            else:
                displaced.append((owner, slot))
        displaced = iter(displaced)
        routes.append(tuple(next(displaced) if pair is None else pair for pair in by_rank))
    return tuple(routes)


def _signature(record):
    trace = record.trace
    return (
        trace["input_ids_hash"],
        trace["labels_hash"],
        trace["mask_hash"],
        trace["pixels_hash"],
        tuple(trace["segment_lengths"]),
        tuple(trace.get("logical_segment_lengths", ())),
        tuple(tuple(grid) for grid in trace["grid"]),
    )


@dataclass
class _Layout:
    routes: tuple
    signatures: tuple
    next_state: tuple
    foreign: dict


class FixedPackLayout:
    """Cold layouts exchange real CPU tensors once. Fixed source phases determine their recurrence."""

    def __init__(self, group, period):
        self.group = group
        self.period = period
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.state = None
        self.layouts = {}
        self.layout = None
        self.step = None
        self.index = 0
        self.batches = ()

    def _learn(self, batches, records):
        # Fixed-mode source selection is a periodic function of the source sample slot.
        local = (
            records[0].samples[0].global_id % self.period,
            (records[-1].samples[-1].global_id + 1) % self.period,
            [sum(prod(grid) for grid in r.trace["grid"]) for r in records],
            [
                (b.lengths, b.segment_lengths, b.logical_segment_lengths,
                 [(k, tuple(t.shape), t.dtype) for k, t in b.as_dict().items()])
                for b in batches
            ],
        )
        all_meta = [None] * self.world
        dist.all_gather_object(all_meta, local, group=self.group)
        state = tuple(item[0] for item in all_meta)
        routes = group_visual_packs([item[2] for item in all_meta])
        foreign = {}
        requests = []
        send_buffers = []
        for execution_slot, route in enumerate(routes):
            for destination, (owner, slot) in enumerate(route):
                if owner == destination or self.rank not in (owner, destination):
                    continue
                lengths, segments, logical_segments, fields = all_meta[owner][3][slot]
                recv = {}
                if self.rank == owner:
                    for tensor in batches[slot].as_dict().values():
                        buffer = tensor.contiguous()
                        send_buffers.append(buffer)
                        requests.append(
                            dist.isend(buffer, dst=dist.get_global_rank(self.group, destination), group=self.group)
                        )
                else:
                    for field, shape, dtype in fields:
                        recv[field] = torch.empty(shape, dtype=dtype, device="cpu")
                        requests.append(
                            dist.irecv(recv[field], src=dist.get_global_rank(self.group, owner), group=self.group)
                        )
                    foreign[execution_slot] = TokenBatch(
                        **recv, lengths=lengths, segment_lengths=segments, logical_segment_lengths=logical_segments,
                    )
        for request in requests:
            request.wait()
        layout = _Layout(routes, tuple(map(_signature, records)), tuple(item[1] for item in all_meta), foreign)
        # The supported recipe has a short deterministic cycle. Limit retained host memory on other fixed streams.
        if len(self.layouts) == 4:
            self.layouts.pop(next(iter(self.layouts)))
        self.layouts[state] = layout
        return layout

    def next_batch(self, loader):
        if self.step != loader.iteration:
            batches = [loader._next_canonical_batch() for _ in range(loader.grad_accumulation)]
            records = loader.pending
            layout = self.layouts.get(self.state)
            if layout is None:
                layout = self._learn(batches, records)
            elif tuple(map(_signature, records)) != layout.signatures:
                raise RuntimeError("Fixed pack content changed at a cached source phase")
            self.layout = layout
            self.state = layout.next_state
            self.batches = tuple(batches)
            self.step, self.index = loader.iteration, 0
        if self.index >= len(self.layout.routes):
            raise RuntimeError("Optimizer update is awaiting commit")
        execution_slot = self.index
        owner, slot = self.layout.routes[execution_slot][self.rank]
        self.index += 1
        return self.batches[slot] if owner == self.rank else self.layout.foreign[execution_slot]

    def check_delivered(self, ga):
        if self.layout is None or self.index != ga:
            raise RuntimeError("Cannot commit before all reordered packs were executed")

    def execution_for_owner(self):
        return [
            (rank, mb)
            for _, rank, mb in sorted(
                (slot, rank, mb)
                for mb, route in enumerate(self.layout.routes)
                for rank, (owner, slot) in enumerate(route)
                if owner == self.rank
            )
        ]

    def route_loss(self, values, telemetry, counts):
        """Return the observed CE and supervised count to the data owner, sharing the existing telemetry reduction."""
        ga = len(self.layout.routes)
        self.check_delivered(ga)
        packet = [0.0] * (2 * self.world * ga)
        for route, (loss_sum, tokens) in zip(self.layout.routes, values, strict=True):
            owner, slot = route[self.rank]
            start = 2 * (owner * ga + slot)
            packet[start : start + 2] = (loss_sum, tokens)
        if telemetry is not None and telemetry.enabled:
            keys = sorted(counts)
            reduced = telemetry.reduce_stats([counts[key] for key in keys] + packet)
            counts = dict(zip(keys, reduced[: len(keys)], strict=True))
            packet = reduced[len(keys) :]
        else:
            tensor = torch.tensor(packet, dtype=torch.float64)
            dist.all_reduce(tensor, group=self.group)
            packet = tensor.tolist()
        start = 2 * self.rank * ga
        local = [(packet[i], packet[i + 1]) for i in range(start, start + 2 * ga, 2)]
        return local, counts
