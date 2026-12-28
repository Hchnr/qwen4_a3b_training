"""Read actual balanced execution slots, not canonical rank order."""

import json
from pathlib import Path


def execution_segments(trace_dir, *, execution_rank, iterations, ga=4, width=16128, world=8):
    """Select one physical THD layout for every requested execution microbatch.

    Trace rows belong to data owners. The scheduler may move them to a
    different execution rank and slot; ignoring this mapping tests the wrong
    work. Validate every rank/slot in each whole optimizer update first.
    """
    if not 0 <= execution_rank < world or ga < 1 or width < 1:
        raise ValueError("invalid execution geometry")
    wanted = tuple(iterations)
    if not wanted or len(set(wanted)) != len(wanted) or min(wanted) < 1:
        raise ValueError("iterations must be distinct positive updates")
    traces = {}
    for owner in range(world):
        path = Path(trace_dir) / f"dp_rank_{owner:05d}.jsonl"
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        traces[owner] = rows
    selected = []
    for iteration in wanted:
        slots = {}
        for owner, rows in traces.items():
            for record in rows:
                if record.get("iteration") != iteration:
                    continue
                if record.get("rank") != owner:
                    raise ValueError("trace owner differs from file rank")
                key = (record.get("execution_rank"), record.get("execution_microbatch"))
                lengths = record.get("segment_lengths")
                if (key in slots or not isinstance(lengths, list) or not lengths
                        or any(type(n) is not int or n < 1 for n in lengths)
                        or sum(lengths) != width):
                    raise ValueError("invalid, duplicate or incomplete packed slot")
                logical = record.get("logical_segment_lengths", ())
                if logical and (len(logical) != len(lengths) or any(
                    type(n) is not int or not 0 < n <= w for n, w in zip(logical, lengths, strict=True)
                )):
                    raise ValueError("invalid logical packed boundaries")
                slots[key] = (tuple(lengths), tuple(logical))
        if set(slots) != {(rank, slot) for rank in range(world) for slot in range(ga)}:
            raise ValueError("update does not contain exactly one pack per execution rank and slot")
        selected.extend(slots[(execution_rank, slot)] for slot in range(ga))
    return selected
