"""Deterministic, lossless record ordering for fixed-budget text packing."""
from functools import lru_cache


def packing_order(indices, lengths, budget, lookahead):
    """Fill packs from bounded lookahead, starting each pack with its oldest record.

    Only record order changes: every input index is emitted exactly once, and
    records are never split. The emitted sequence works with the existing
    next-fit packer, including its fixed trailing padding and label masking.
    """
    if type(budget) is not int or budget < 1 or type(lookahead) is not int or lookahead < 1:
        raise ValueError("Packing budget and lookahead must be positive integers")
    source = iter(indices)
    pending = []

    def refill():
        while len(pending) < lookahead:
            index = next(source, None)
            if index is None:
                break
            size = int(lengths[index])
            if not 0 < size <= budget:
                raise ValueError("Text record does not fit the packing budget")
            pending.append((index, size))

    refill()
    remaining = budget
    ordered = []
    while pending:
        if remaining == budget:
            selected = 0
        else:
            selected, largest = -1, 0
            for i, (_, size) in enumerate(pending):
                if largest < size <= remaining:
                    selected, largest = i, size
            if selected < 0:
                remaining = budget
                continue
        index, size = pending.pop(selected)
        ordered.append(index)
        remaining -= size
        if remaining == 0:
            remaining = budget
        refill()
    return tuple(ordered)


class PackedTextSharder:
    """Reorder within each existing rank/epoch shard, preserving cursor semantics."""

    def __init__(self, base, lengths, budget, lookahead):
        self.base = base
        self.lengths = lengths
        self.budget = budget
        self.lookahead = lookahead
        self._order = lru_cache(maxsize=2)(self._make_order)

    def stream_length(self, epoch, stream_id):
        return self.base.stream_length(epoch, stream_id)

    def _make_order(self, epoch, stream_id):
        indices = (self.base.index_at(epoch, stream_id, p)
                   for p in range(self.stream_length(epoch, stream_id)))
        return packing_order(indices, self.lengths, self.budget, self.lookahead)

    def index_at(self, epoch, stream_id, position):
        if not 0 <= position < self.stream_length(epoch, stream_id):
            raise IndexError(f"stream position outside epoch: {position}")
        return self._order(epoch, stream_id)[position]
