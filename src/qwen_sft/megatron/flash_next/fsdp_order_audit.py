"""Opt-in, once-per-run snapshot of the already-recorded MFSDP execution order.

The recorder reads Python metadata only: it does not inspect tensor values,
synchronize CUDA, schedule communication or alter the FSDP cursor. It must be
called after the first successful training backward completed its recording.
"""
import json
import os
from pathlib import Path
import torch.distributed as dist


def synchronize_order_errors(error):
    failures = [None] * dist.get_world_size()
    dist.all_gather_object(failures, None if error is None else f'{type(error).__name__}: {error}')
    if any(failures):
        raise RuntimeError(f'FSDP order audit failed across WORLD ranks: {failures}') from error


def snapshot_recorded_order(fsdp_context, *, rank, world_size, iteration):
    if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
        raise ValueError('invalid FSDP order rank/world')
    if type(iteration) is not int or iteration != 1:
        raise ValueError('FSDP order audit only supports the first fresh update')
    if (getattr(fsdp_context, '_recording_execution_order', None) is not False
            or getattr(getattr(fsdp_context, 'prefetch_order', None), 'name', None) != 'RECORDED'):
        raise RuntimeError('MFSDP recorded execution order is not yet finalized')
    order = fsdp_context.execution_order
    cursor = order.position
    events = []
    for item in order:
        name = item.module.name
        count = item.module.num_parameter_elements
        kind = getattr(item.kind, 'name', None)
        if not isinstance(name, str) or type(count) is not int or count < 0 or kind not in {
            'PRE_FORWARD', 'PRE_BACKWARD', 'POST_ACCUMULATE_GRAD'
        }:
            raise ValueError('invalid recorded FSDP event')
        events.append({'name': name, 'kind': kind, 'parameter_elements': count})
    if not events or order.position != cursor:
        raise RuntimeError('MFSDP order is empty or iteration changed its cursor')
    return {'schema_version': 1, 'rank': rank, 'world_size': world_size, 'iteration': iteration,
            'prefetch_order': 'RECORDED', 'cursor': cursor, 'events': events,
            'note': 'Recorded hook order; not a stream timeline, a memory peak, or proof of actual overlap.'}


def write_recorded_order(fsdp_context, out: Path, *, rank, world_size, iteration):
    data = snapshot_recorded_order(fsdp_context, rank=rank, world_size=world_size, iteration=iteration)
    directory = Path(out) / 'fsdp_execution_order'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'rank_{rank:05d}.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return path
