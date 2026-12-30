#!/usr/bin/env python3
"""CPU/Gloo real-data audit. No GPU use, no model execution, no performance claim.

Run each config separately on WORLD16 using the same pinned code and source.
Each rank writes exclusively to its own local output. The compare command below
matches common per-rank source prefixes, not optimizer trajectories.
"""
import argparse
import hashlib
import json
import os
import re
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer, batch_loss_counts
from qwen_sft.sft.conversation import IMAGE_TOKEN_ID, VISION_START_ID, VISION_END_ID


def digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(f'{tensor.dtype}/{tuple(tensor.shape)}\0'.encode())
    h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def check_pack(batch, delivered, sequence_length):
    if tuple(batch.input_ids.shape) != (1, sequence_length):
        raise ValueError('physical padding length differs from config')
    samples = [s.to_record() for s in delivered.samples]
    if not samples:
        raise ValueError('variable packing requires sample identities')
    cursor = pixels = grids = 0
    ce = mtp = trunk = mtp_qsa = 0
    sample_mtp = []
    for sample in samples:
        length = sample['sequence_length']
        if length <= 0:
            raise ValueError('invalid sample length')
        for field, key in [('input_ids', 'input_ids_hash'), ('labels', 'labels_hash'),
                           ('loss_mask', 'mask_hash')]:
            if digest(getattr(batch, field)[:, cursor:cursor+length]) != sample[key]:
                raise ValueError(f'sample {sample["key"]}: packed {field} differs from native sample')
        grid = sample['grid']
        if (not isinstance(grid, list) or len(grid)!=1 or len(grid[0])!=3
                or any(type(n) is not int for n in grid[0])):
            raise ValueError('Action58 sample requires one native image grid')
        t,h,w=grid[0]
        if t!=1 or h<=0 or w<=0 or h%2 or w%2:
            raise ValueError('Action58 image grid geometry differs')
        tokens=t*h*w//4
        if sample.get('vision_tokens')!=tokens:
            raise ValueError('sample image token count differs from grid')
        if batch.image_grid_thw[grids:grids+len(grid)].tolist() != grid:
            raise ValueError(f'sample {sample["key"]}: image grid differs')
        n = sum(t*h*w for t, h, w in grid)
        if batch.pixel_values.ndim!=2 or batch.pixel_values.shape[1]!=3*2*16*16:
            raise ValueError('native image patch width differs')
        if digest(batch.pixel_values[pixels:pixels+n]) != sample['pixels_hash']:
            raise ValueError(f'sample {sample["key"]}: image patches differ')
        mask = batch.loss_mask[0, cursor:cursor+length]
        ids=batch.input_ids[0,cursor:cursor+length]
        positions=ids.eq(IMAGE_TOKEN_ID).nonzero().flatten().tolist()
        if (len(positions)!=tokens or not positions or positions!=list(range(positions[0],positions[0]+tokens))
                or positions[0]==0 or positions[-1]+1>=length
                or int(ids[positions[0]-1])!=VISION_START_ID or int(ids[positions[-1]+1])!=VISION_END_ID
                or int(ids.eq(VISION_START_ID).sum())!=1 or int(ids.eq(VISION_END_ID).sum())!=1):
            raise ValueError('sample image tokens or delimiters differ from grid')
        if sample.get('supervised_tokens')!=int(mask.sum()):
            raise ValueError('sample supervision differs from actual loss mask')
        ce += int(mask.sum())
        local_mtp=int(mask[1:].sum());sample_mtp.append(local_mtp);mtp += local_mtp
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
            'ce': ce, 'mtp': mtp, 'sample_mtp_counts': sample_mtp,
            'qsa': list(counts.qsa), 'image_patches': pixels}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='new node-local directory')
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--audit-session', required=True)
    args = p.parse_args()
    if not 1 <= args.steps <= 60:
        p.error('steps must be 1..60')
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{15,127}',args.audit_session) is None:
        p.error('audit-session must be a unique 16..128 character identifier')
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / f'rank{rank:02d}.jsonl'
    runtime = LoaderRuntime()
    try:
        with log_path.open('x', buffering=1) as out:
            def emit(record):
                out.write(json.dumps(record, sort_keys=True) + '\n')
            try:
                settings = load_run_settings(args.config)
                if dist.get_world_size() != 16:
                    raise ValueError('audit requires WORLD16')
                if (settings.data.flash_context_mode != 'native' or not settings.sft.packing
                    or not settings.sft.fixed_length_padding or settings.sft.sequence_length not in (2048, 4096)
                    or settings.sft.max_sequence_length != settings.sft.sequence_length
                    or settings.data.mode != 'fixed'):
                    raise ValueError('audit requires native fixed Action58 packing and 2K/4K fixed padding')
                ga = settings.gradient_accumulation(16)
                emit({'event': 'start', 'rank': rank, 'world_size': 16, 'ga': ga,
                      'settings_fingerprint': settings.fingerprint, 'steps': args.steps,
                      'sequence_length': settings.sft.sequence_length,'audit_session':args.audit_session,
                      'audit_started_utc':datetime.now(timezone.utc).isoformat()})
                loader = build_action58_loader(settings, runtime, dp_group=dist.group.WORLD)
                buffer = UpdateBatchBuffer(loader, accumulation=ga, dp_group=dist.group.WORLD,
                                           reduction_device='cpu')
                for step in range(1, args.steps + 1):
                    counts = buffer.begin_update()
                    records = []
                    for i in range(ga):
                        batch = next(buffer)
                        records.append(check_pack(batch, loader.pending[i], settings.sft.sequence_length))
                    loader.commit_update(step)
                    buffer.finish_update()
                    emit({'event': 'update', 'step': step, 'packs': records,
                          'global_counts': [counts.ce, counts.mtp, *counts.qsa]})
                emit({'event': 'complete', 'rank': rank, 'steps': args.steps})
            except BaseException as exc:
                # Preserve the complete exception chain, including SequenceBudgetError
                # and sample/source identity; a failed sample is never truncated or skipped.
                emit({'event': 'failure', 'rank': rank, 'type': type(exc).__name__,
                      'error': str(exc), 'traceback': traceback.format_exc()})
                raise
    finally:
        runtime.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
