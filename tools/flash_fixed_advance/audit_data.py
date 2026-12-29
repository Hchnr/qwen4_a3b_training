#!/usr/bin/env python3
"""CPU/Gloo advancing-source real-data audit; not a GPU performance benchmark.

Run each config separately on WORLD16 using the same pinned code and source.
Each rank writes exclusively to its own local output. The compare command below
matches common per-rank source prefixes, not optimizer trajectories.
"""
import argparse
import hashlib
import json
import os
import traceback
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer, batch_loss_counts


def digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(f'{tensor.dtype}/{tuple(tensor.shape)}\0'.encode())
    h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def check_sample_metadata(sample, chunk_rows):
    """Require a complete selected action chunk and no skipped candidates."""
    if sample.get('skips') != []:
        raise ValueError('fixed_advance sample has skipped candidates')
    chunk = sample.get('chunk')
    if type(chunk_rows) is not int or chunk_rows < 1 or type(chunk) is not int or chunk < 0:
        raise ValueError('invalid selected action chunk identity')
    start = chunk * chunk_rows
    if sample.get('requested_rows') != [start, start + chunk_rows - 1]:
        raise ValueError('action chunk identity differs from requested rows')


def check_pack(batch, delivered, sequence_length, chunk_rows):
    if tuple(batch.input_ids.shape) != (1, sequence_length):
        raise ValueError('physical padding length differs from config')
    samples = [s.to_record() for s in delivered.samples]
    if not samples:
        raise ValueError('variable packing requires sample identities')
    cursor = pixels = grids = 0
    ce = mtp = trunk = mtp_qsa = 0
    for sample in samples:
        check_sample_metadata(sample, chunk_rows)
        length = sample['sequence_length']
        if length <= 0:
            raise ValueError('invalid sample length')
        for field, key in [('input_ids', 'input_ids_hash'), ('labels', 'labels_hash'),
                           ('loss_mask', 'mask_hash')]:
            if digest(getattr(batch, field)[:, cursor:cursor+length]) != sample[key]:
                raise ValueError(f'sample {sample["key"]}: packed {field} differs from native sample')
        grid = sample['grid']
        if batch.image_grid_thw[grids:grids+len(grid)].tolist() != grid:
            raise ValueError(f'sample {sample["key"]}: image grid differs')
        n = sum(t*h*w for t, h, w in grid)
        if digest(batch.pixel_values[pixels:pixels+n]) != sample['pixels_hash']:
            raise ValueError(f'sample {sample["key"]}: image patches differ')
        mask = batch.loss_mask[0, cursor:cursor+length]
        ce += int(mask.sum())
        mtp += int(mask[1:].sum())
        trunk += max(0, length - 3)
        mtp_qsa += max(0, length - 4)
        cursor += length
        pixels += n
        grids += len(grid)
    if cursor != batch.lengths.physical or pixels != len(batch.pixel_values) or grids != len(batch.image_grid_thw):
        raise ValueError('sample tokens or image patches do not exactly cover packed inputs')
    if list(batch.segment_lengths[:len(samples)]) != [s['sequence_length'] for s in samples]:
        raise ValueError('sample and packed segment boundaries differ')
    if batch.loss_mask[0, cursor:].any():
        raise ValueError('padding carries loss')
    counts = batch_loss_counts(batch)
    if (counts.ce, counts.mtp, counts.qsa) != (ce, mtp, (trunk,) * 12 + (mtp_qsa,)):
        raise ValueError('CE/MTP/QSA denominators disagree with independent sample counts')
    return {'samples': samples, 'segment_lengths': list(batch.segment_lengths),
            'valid_tokens': cursor, 'padding_tokens': batch.padding_tokens,
            'ce': ce, 'mtp': mtp, 'qsa': list(counts.qsa), 'image_patches': pixels}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--single-rank-smoke', action='store_true',
                   help='WORLD1 data-only smoke; reduces GBS to 4. Does not substitute for WORLD16.')
    args = p.parse_args()
    if not 2 <= args.steps <= 8:
        p.error('steps must be 2..8 so cursor replay is exercised')
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(minutes=10))
    rank, world = dist.get_rank(), dist.get_world_size()
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = LoaderRuntime()
    try:
        with (args.output / f'rank{rank:02d}.jsonl').open('x', buffering=1) as out:
            def emit(record):
                out.write(json.dumps(record, sort_keys=True) + '\n')
            try:
                settings = load_run_settings(args.config)
                if world != (1 if args.single_rank_smoke else 16):
                    raise ValueError('expected WORLD16, or WORLD1 with --single-rank-smoke')
                if args.single_rank_smoke:
                    settings = replace(settings, train=replace(settings.train, global_batch_size=4))
                if (settings.data.mode != 'fixed_advance' or tuple(settings.data.fixed_sources) != (27,30,52)
                    or settings.data.flash_context_mode != 'native' or settings.data.max_candidate_skips != 0
                    or not settings.sft.packing or not settings.sft.fixed_length_padding
                    or settings.sft.sequence_length != 2048 or settings.sft.max_sequence_length != 2048
                    or settings.sft.pack_token_budget != 2048):
                    raise ValueError('requires 2K fixed-advance three-source diagnostic without skips')
                ga = settings.gradient_accumulation(world)
                emit({'event': 'start', 'rank': rank, 'world_size': world, 'ga': ga,
                      'smoke_only': args.single_rank_smoke, 'settings_fingerprint': settings.fingerprint,
                      'steps': args.steps, 'sequence_length': settings.sft.sequence_length})
                loader = build_action58_loader(settings, runtime, dp_group=dist.group.WORLD)
                buffer = UpdateBatchBuffer(loader, accumulation=ga, dp_group=dist.group.WORLD,
                                           reduction_device='cpu')

                def run_update(step):
                    counts = buffer.begin_update()
                    records = []
                    for i in range(ga):
                        batch = next(buffer)
                        records.append(check_pack(batch, loader.pending[i], settings.sft.sequence_length,
                                                  settings.sft.chunk_rows))
                    loader.commit_update(step)
                    buffer.finish_update()
                    return {'step': step, 'packs': records,
                            'global_counts': [counts.ce, counts.mtp, *counts.qsa]}

                first = run_update(1)
                emit({'event':'update', **first})
                saved = buffer.save_state()
                records = []
                for step in range(2, args.steps + 1):
                    record = run_update(step)
                    records.append(record)
                    emit({'event':'update', **record})
                # Identity includes each source, epoch and window index. Disjointness
                # across ranks is required only within the same source and epoch.
                sample_keys = [(sample['source'], sample['epoch'], sample['index'])
                               for record in [first, *records] for pack in record['packs']
                               for sample in pack['samples']]
                gathered = [None] * world
                dist.all_gather_object(gathered, sample_keys)
                owners = {}
                for owner, keys in enumerate(gathered):
                    for key in keys:
                        key = tuple(key)
                        if key in owners:
                            raise RuntimeError(f'window identity repeated within epoch: {key} / {owners[key]},{owner}')
                        owners[key] = owner
                runtime.close()
                runtime = LoaderRuntime()
                loader = build_action58_loader(settings, runtime, dp_group=dist.group.WORLD)
                buffer = UpdateBatchBuffer(loader, accumulation=ga, dp_group=dist.group.WORLD,
                                           reduction_device='cpu')
                buffer.restore_state(saved)
                replay = run_update(2)
                if replay != records[0]:
                    raise RuntimeError('replayed second update differs in data, boundaries or global loss denominators')
                emit({'event':'replay_match', 'step':2})
                emit({'event':'complete', 'rank':rank, 'steps':args.steps,
                      'local_sample_occurrences':len(sample_keys), 'world_unique_windows':len(owners)})
            except BaseException as exc:
                emit({'event':'failure', 'rank':rank, 'type':type(exc).__name__,
                      'error':str(exc), 'traceback':traceback.format_exc()})
                raise
    finally:
        runtime.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
