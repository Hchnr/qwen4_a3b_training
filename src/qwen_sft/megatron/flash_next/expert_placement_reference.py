"""CPU reference for a static expert-slot permutation; not a training adapter.

Megatron's all-to-all dispatcher owns contiguous *physical* expert slots.  The
router, checkpoint and metrics use logical expert IDs.  This module only
checks and exercises their mapping on complete CPU tensors.  It is not wired
into model construction and cannot move EP/EDP shards, TE extra state, or a
real distributed optimizer/checkpoint.  Do not use it for production resume.
"""
from dataclasses import dataclass
import hashlib
import json
from collections.abc import Mapping

import torch


@dataclass(frozen=True)
class ExpertPlacement:
    """An immutable physical-slot -> logical-expert mapping, ordered by EP rank."""

    logical_by_physical: tuple[int, ...]
    ep_size: int

    def __post_init__(self):
        values = self.logical_by_physical
        if not isinstance(values, tuple) or not values or any(type(x) is not int for x in values):
            raise ValueError('expert mapping must be a nonempty tuple of integer IDs')
        if type(self.ep_size) is not int or self.ep_size < 1 or len(values) % self.ep_size:
            raise ValueError('expert count must be divisible by EP size')
        if sorted(values) != list(range(len(values))):
            raise ValueError('expert mapping must be an exact permutation')

    @property
    def experts(self):
        return len(self.logical_by_physical)

    @property
    def physical_by_logical(self):
        inverse = [0] * self.experts
        for physical, logical in enumerate(self.logical_by_physical):
            inverse[logical] = physical
        return tuple(inverse)

    @property
    def experts_per_rank(self):
        return self.experts // self.ep_size

    def logical_ids_for_rank(self, rank):
        if type(rank) is not int or not 0 <= rank < self.ep_size:
            raise ValueError('invalid EP rank')
        first = rank * self.experts_per_rank
        return self.logical_by_physical[first:first + self.experts_per_rank]

    def _indices(self, tensor, values):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu':
            raise ValueError('reference accepts complete CPU tensors only')
        return torch.tensor(values, dtype=torch.long, device=tensor.device)

    def route_to_physical(self, probs, routing_map, *, topk):
        """Permute dense router outputs *after* logical top-k; preserve autograd."""
        if (not isinstance(probs, torch.Tensor) or not isinstance(routing_map, torch.Tensor)
                or probs.device.type != 'cpu' or routing_map.device.type != 'cpu'
                or probs.ndim != 2 or probs.shape != routing_map.shape
                or probs.shape[1] != self.experts or routing_map.dtype != torch.bool
                or not probs.is_floating_point() or type(topk) is not int or not 1 <= topk <= self.experts):
            raise ValueError('expected full-width CPU floating probabilities and boolean routing map')
        if not bool(torch.all(routing_map.sum(dim=1) == topk)):
            raise ValueError('reference requires exactly top-k non-dropped assignments per token')
        if not bool(torch.isfinite(probs).all()) or not bool(torch.all(probs.masked_select(~routing_map) == 0)):
            raise ValueError('router probabilities must be finite and zero outside routing map')
        order = self._indices(probs, self.logical_by_physical)
        return probs.index_select(1, order), routing_map.index_select(1, order)

    def logical_to_physical(self, tensor, *, expert_axis=0):
        """Reorder a complete expert-indexed tensor; not a sharded checkpoint."""
        return self._reorder(tensor, expert_axis, self.logical_by_physical)

    def physical_to_logical(self, tensor, *, expert_axis=0):
        return self._reorder(tensor, expert_axis, self.physical_by_logical)

    def _reorder(self, tensor, axis, order):
        indices = self._indices(tensor, order)
        if type(axis) is not int or not -tensor.ndim <= axis < tensor.ndim:
            raise ValueError('invalid expert axis')
        if tensor.shape[axis] != self.experts:
            raise ValueError('expert axis must contain all logical experts')
        return tensor.index_select(axis, indices)


@dataclass(frozen=True)
class PlacementBook:
    """Validated offline candidate with explicit ordered layer identities."""

    layer_names: tuple[str, ...]
    placements: tuple[ExpertPlacement, ...]

    def __post_init__(self):
        if (not isinstance(self.layer_names, tuple) or not self.layer_names
                or any(not isinstance(x, str) or not x for x in self.layer_names)
                or len(set(self.layer_names)) != len(self.layer_names)
                or not isinstance(self.placements, tuple) or len(self.placements) != len(self.layer_names)
                or any(not isinstance(x, ExpertPlacement) for x in self.placements)):
            raise ValueError('invalid layer-to-placement association')
        topology = (self.placements[0].experts, self.placements[0].ep_size)
        if any((p.experts, p.ep_size) != topology for p in self.placements):
            raise ValueError('all layer placements must share one topology')

    @classmethod
    def from_offline_document(cls, document, *, expected_layers, expected_experts, expected_ep_size):
        """Validate analysis-v1 candidate; never grants runtime authorization."""
        if not isinstance(document, Mapping) or document.get('format') != 'offline_expert_placement_v1':
            raise ValueError('unsupported placement format')
        if (type(expected_experts) is not int or type(expected_ep_size) is not int
                or type(document.get('experts')) is not int or document['experts'] != expected_experts
                or type(document.get('ep_size')) is not int or document['ep_size'] != expected_ep_size):
            raise ValueError('expert or EP topology mismatch')
        if (not isinstance(expected_layers, tuple) or not expected_layers
                or any(not isinstance(x, str) or not x for x in expected_layers)
                or len(set(expected_layers)) != len(expected_layers)):
            raise ValueError('expected layer identities must be a unique nonempty tuple')
        if document.get('layers') != list(expected_layers):
            raise ValueError('candidate layer identities or order mismatch')
        by_layer = document.get('logical_experts_by_layer_and_owner')
        if not isinstance(by_layer, list) or len(by_layer) != len(expected_layers):
            raise ValueError('missing or extra layers')
        if expected_ep_size < 1 or expected_experts < 1 or expected_experts % expected_ep_size:
            raise ValueError('invalid expected topology')
        per_rank = expected_experts // expected_ep_size
        placements = []
        for owners in by_layer:
            if (not isinstance(owners, list) or len(owners) != expected_ep_size
                    or any(not isinstance(group, list) or len(group) != per_rank for group in owners)):
                raise ValueError('every EP owner must have exactly its share of experts')
            placements.append(ExpertPlacement(tuple(x for group in owners for x in group), expected_ep_size))
        return cls(expected_layers, tuple(placements))

    @property
    def mapping_sha256(self):
        payload = {'schema': 'expert-placement-reference-v1', 'layers': list(self.layer_names),
                   'ep_size': self.placements[0].ep_size,
                   'physical_to_logical': [list(x.logical_by_physical) for x in self.placements]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
