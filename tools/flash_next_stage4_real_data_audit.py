"""Offline fixed-sample Stage4 re-fetch and colator audit; never a trainer.

All source records and per-sample digests remain in memory.  Only aggregate
counts are emitted.  This is a simulated DP16 audit in one CPU process; it
does not establish distributed execution, augmentation RNG, resume, model
numerics, or MFU.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

if __package__:
    from .flash_next_omp8_sanitize_evidence import FIELDS
    from .flash_next_stage4_private_plan import audit_plans
    from .flash_next_stage4_private_replay import _rebuild_against_archive
else:
    from flash_next_omp8_sanitize_evidence import FIELDS
    from flash_next_stage4_private_plan import audit_plans
    from flash_next_stage4_private_replay import _rebuild_against_archive


REQUIRED_SAMPLE_TRACE = frozenset(('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash', 'grid',
                                   'supervised_tokens', 'sequence_length', 'vision_tokens', 'state_dims',
                                   'camera_valid', 'media_delta_s', 'action_rows', 'action_scalars',
                                   'requested_rows'))


def _json_value(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def check_occurrence(occurrence, loader, sharders):
    """Refetch one occurrence using its original DP16 source stream."""
    from qwen_sft.data.loader import Candidate
    from qwen_sft.data.schedule import stable_seed

    sample = occurrence['sample']
    rank = occurrence['origin_rank']
    fields = ('rank', 'global_id', 'source', 'worker', 'epoch', 'position', 'index', 'chunk')
    if any(type(sample.get(k)) is not int or sample[k] < 0 for k in fields):
        raise ValueError('invalid occurrence identity')
    if (type(rank) is not int or not 0 <= rank < 16 or sample['rank'] != rank
            or sample.get('skips') != [] or sample['epoch'] != 0 or sample['position'] != 0):
        raise ValueError('invalid fixed-source origin')
    source, worker = sample['source'], sample['worker']
    if source not in sharders or not 0 <= worker < loader._workers[source]:
        raise ValueError('invalid fixed-source worker')
    if loader.schedule.source_at(sample['global_id']) != source:
        raise ValueError('source schedule mismatch')
    stream = rank * loader._workers[source] + worker
    if sharders[source].index_at(sample['epoch'], stream, sample['position']) != sample['index']:
        raise ValueError('original source stream mismatch')
    seed = stable_seed('window', loader.schedule.seed, source, sample['index'], sample['epoch'])
    candidate = Candidate(sample['global_id'], source, worker, sample['epoch'],
                          sample['position'], sample['index'], seed)
    fetched = loader.fetch(candidate)
    if fetched.key != sample.get('key') or fetched.chunk != sample['chunk']:
        raise ValueError('refetched sample identity mismatch')
    if (not REQUIRED_SAMPLE_TRACE.issubset(fetched.trace)
            or any(k not in sample or _json_value(v) != sample[k] for k, v in fetched.trace.items())):
        raise ValueError('refetched sample content mismatch')
    return fetched


def check_source_pack(expected, fetched, loader):
    """Check the actual original collator against the archived pack record."""
    _, trace = loader.collate(tuple(fetched))
    first = expected['samples'][0]
    for name in FIELDS:
        if name == 'samples':
            continue  # each occurrence is checked separately
        value = trace[name] if name in trace else first[name]
        if _json_value(value) != expected[name]:
            raise ValueError('original pack content mismatch')


def check_pack(batches, physical, *, precompute_mrope):
    """Check real collator bytes, real segments, image order and mRoPE."""
    import torch
    from qwen_sft.sft.collate import collate_microbatch

    packed = collate_microbatch(tuple(batches), padding_length=physical,
                                max_segment_length=2048, precompute_mrope=precompute_mrope)
    if (packed.pixel_values.numel() == 0 or packed.image_grid_thw.numel() == 0
            or not bool((packed.image_grid_thw > 0).all())):
        raise ValueError('missing image input')
    lengths = tuple(b.lengths.physical for b in batches)
    if tuple(packed.segment_lengths[:len(lengths)]) != lengths:
        raise ValueError('document boundary mismatch')
    if sum(lengths) != packed.lengths.physical or packed.input_ids.shape[1] != physical:
        raise ValueError('physical geometry mismatch')
    for field in ('input_ids', 'labels', 'loss_mask'):
        actual = getattr(packed, field)[..., :sum(lengths)]
        if not torch.equal(actual, torch.cat([getattr(b, field) for b in batches], dim=-1)):
            raise ValueError('token content mismatch')
    for field in ('pixel_values', 'image_grid_thw'):
        if not torch.equal(getattr(packed, field), torch.cat([getattr(b, field) for b in batches])):
            raise ValueError('image content mismatch')
    if precompute_mrope:
        offset = 0
        for batch in batches:
            standalone = collate_microbatch((batch,), max_segment_length=2048, precompute_mrope=True)
            end = offset + batch.lengths.physical
            if not torch.equal(packed.position_ids[..., offset:end], standalone.position_ids):
                raise ValueError('document mRoPE mismatch')
            offset = end
    return packed


def merge_sixk_plan(rank_plan):
    """Derive one D pack from the same rank's two C packs, preserving order."""
    packs = rank_plan.get('packs')
    if not isinstance(packs, list) or len(packs) != 2 or any(not isinstance(p, list) or not p for p in packs):
        raise ValueError('six-kiloposition plan requires two nonempty source packs')
    merged = [occurrence for pack in packs for occurrence in pack]
    if not 1 <= len(merged) <= 8:
        raise ValueError('six-kiloposition document cap exceeded')
    lengths = [(x['sample'].get('sequence_length'), x['sample'].get('vision_tokens')) for x in merged]
    if any(type(n) is not int or type(v) is not int or not 0 <= v <= n <= 2048 or n < 1
           for n, v in lengths):
        raise ValueError('invalid six-kiloposition document geometry')
    if sum(n for n, _ in lengths) > 6144 or sum(v for _, v in lengths) > 1954:
        raise ValueError('six-kiloposition capacity exceeded')
    return merged


def audit_documents(documents, summary, loader, *, precompute_mrope=True, on_step=None):
    from qwen_sft.data.schedule import EpisodeSharder
    from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts

    audit_plans(documents, summary)
    if loader.schedule.mode != 'fixed' or loader.physical_workers or loader.prefetch_limit:
        raise ValueError('requires synchronous fixed-source loader')
    sharders = {source: EpisodeSharder(sharder.blocks, seed=loader.schedule.seed,
                                       total_streams=16 * loader._workers[source])
                for source, sharder in loader._sharders.items()}
    counts = Counter()
    for step in range(10, 16):
        for node in (0, 1):
            group = documents[node]['steps'][step - 10]
            cache = {}
            sums = {name: [0] * 15 for name in ('A', 'A_prime', 'B', 'C', 'D')}
            for row in group['source_packs']:
                fetched = []
                for sample_slot, sample in enumerate(row['fingerprint_fields']['samples']):
                    occurrence = {'origin_rank': row['origin_rank'], 'sample': sample}
                    item = check_occurrence(occurrence, loader, sharders)
                    cache[(row['origin_rank'], row['pack_slot'], sample_slot)] = item
                    fetched.append(item)
                    counts['source_occurrences'] += 1
                check_source_pack(row['fingerprint_fields'], fetched, loader)
                batch = check_pack([item.batch for item in fetched], 2048, precompute_mrope=precompute_mrope)
                c = batch_loss_counts(batch)
                for i, value in enumerate((c.ce, c.mtp, *c.qsa)):
                    sums['A'][i] += value
                counts['source_packs'] += 1
            for name, physical in (('A_prime', 2048), ('B', 2048), ('C', 3072)):
                for rank in group['variants'][name]:
                    for pack in rank['packs']:
                        batches = []
                        for occurrence in pack:
                            key = (occurrence['origin_rank'], occurrence['pack_slot'], occurrence['sample_slot'])
                            if key not in cache:
                                raise ValueError('unknown source occurrence')
                            batches.append(cache[key].batch)
                        batch = check_pack(batches, physical, precompute_mrope=precompute_mrope)
                        c = batch_loss_counts(batch)
                        for i, value in enumerate((c.ce, c.mtp, *c.qsa)):
                            sums[name][i] += value
                        counts[name + '_packs'] += 1
            for rank in group['variants']['C']:
                pack = merge_sixk_plan(rank)
                batches = []
                for occurrence in pack:
                    key = (occurrence['origin_rank'], occurrence['pack_slot'], occurrence['sample_slot'])
                    if key not in cache:
                        raise ValueError('unknown six-kiloposition source occurrence')
                    batches.append(cache[key].batch)
                batch = check_pack(batches, 6144, precompute_mrope=precompute_mrope)
                c = batch_loss_counts(batch)
                for i, value in enumerate((c.ce, c.mtp, *c.qsa)):
                    sums['D'][i] += value
                counts['D_packs'] += 1
            if any(sums[name] != sums['A'] for name in ('A_prime', 'B', 'C', 'D')):
                raise ValueError('node update loss denominators differ')
            counts['node_updates'] += 1
        if on_step is not None:
            on_step(step)
    return {'status': 'PASS', 'counts': dict(counts), 'scope': 'six historical fixed-source steps; simulated DP16; CPU only',
            'mrope_checked': precompute_mrope, 'training_authorized': False, 'mfu': None}


def _readonly_metadata(root, *, stride, cache_dir):
    from qwen_sft.data._cosmos import episode_metadata_cache as module
    if not cache_dir or stride <= 0:
        raise ValueError('existing metadata cache required')
    metadata = module.source_signature(root)
    key = hashlib.sha256(json.dumps({'version': module._VERSION, 'root': str(Path(root)),
                                    'metadata': metadata, 'stride': stride}, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / (key + '.arrow')
    if not path.is_file():
        raise RuntimeError('required metadata cache missing')
    value = module._read(path, key, metadata)
    if not value.cache_hit:
        raise RuntimeError('metadata cache miss')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--trace-root', type=Path, required=True)
    parser.add_argument('--redacted-archive', type=Path, required=True)
    parser.add_argument('--archive-sha256', required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CUDA must be explicitly disabled')
    documents, summary = _rebuild_against_archive(args.trace_root, args.redacted_archive, args.archive_sha256)
    from qwen_sft.config import load_run_settings
    from qwen_sft.data import action58, windows
    from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
    import torch
    torch.set_num_threads(1)
    settings = load_run_settings(args.config)
    if (settings.data.mode != 'fixed' or settings.sft.sequence_length != 2048
            or settings.gradient_accumulation(16) != 4 or not settings.sft.packing):
        raise ValueError('requires the original fixed-source 2K GA4 geometry')
    runtime = LoaderRuntime()
    progress_stream = sys.stdout
    try:
        with ExitStack() as stack, open(os.devnull, 'w') as quiet:
            stack.enter_context(redirect_stdout(quiet))
            stack.enter_context(redirect_stderr(quiet))
            stack.enter_context(patch.object(action58.dist, 'is_initialized', return_value=True))
            stack.enter_context(patch.object(action58.dist, 'get_rank', return_value=0))
            stack.enter_context(patch.object(action58.dist, 'get_world_size', return_value=16))
            stack.enter_context(patch.object(action58.dist, 'all_gather_object',
                                            side_effect=lambda out, value, group=None: out.__setitem__(slice(None), [value] * 16)))
            stack.enter_context(patch.object(windows, 'load_episode_metadata', side_effect=_readonly_metadata))
            loader = build_action58_loader(settings, runtime)
            result = audit_documents(documents, summary, loader,
                                     on_step=lambda step: print(json.dumps({'completed_step': step}),
                                                                file=progress_stream, flush=True))
    finally:
        runtime.close()
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Errors may contain sensitive paths, sample keys or content: do not print them.
        result = {'status': 'INCOMPLETE', 'error_type': type(exc).__name__,
                  'training_authorized': False, 'mfu': None}
        if (isinstance(exc, ModuleNotFoundError) and isinstance(exc.name, str)
                and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9.]*', exc.name)):
            result['missing_module'] = exc.name
        print(json.dumps(result), flush=True)
        raise SystemExit(1) from None
