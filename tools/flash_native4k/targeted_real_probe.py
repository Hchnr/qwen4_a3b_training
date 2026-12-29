#!/usr/bin/env python3
"""Single-CPU-rank probe of 3 trace-identified real windows; not a loader gate.

Requires explicit pre-identified Arrow file/batch/row mappings; performs no
source/episode directory scan, distributed calls or GPU operations. Each real
window is decoded once, encoded at both budgets and repeated only in memory to
exercise fixed-source packing. Production 58-source registry and WORLD16 are
not validated by this deliberately bounded probe.
"""
import argparse
import hashlib
import json
import os
import tomllib
import traceback
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import _batch_trace
from qwen_sft.data.catalogs import SourceSpec, build_registry, resolve_path
from qwen_sft.data.windows import Drop, WindowReader
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
from qwen_sft.sft.action_text import select_chunk
from qwen_sft.sft.collate import collate_microbatch, collate_one
from qwen_sft.sft.conversation import QwenSFTEncoder
from tools.flash_native4k.audit_data import check_pack


def write(out, event, **values):
    out.write(json.dumps({'event': event, **values}, sort_keys=True) + '\n')
    out.flush()


def source_subset(settings):
    path = Path(settings.data.manifest_toml)
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != settings.data.manifest_sha256:
        raise ValueError('manifest digest mismatch')
    data = tomllib.loads(contents.decode())['dataloader_train']
    pairs = [[x['path'], x['ratio']] for x in data['datasets']]
    manifest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    if manifest != settings.data.ordered_pairs_sha256 or settings.data.fixed_sources != (27, 30, 52):
        raise ValueError('unexpected ordered manifest or fixed sources')
    media = data['media']
    sources = []
    for position in settings.data.fixed_sources:
        entry = data['datasets'][position]
        catalog = resolve_path(path.parent, entry['path'])
        with pq.ParquetFile(catalog) as file:
            row = file.read(columns=['type', 'dataset', 'data']).to_pylist()[0]
        publication = json.loads(row['data'])
        if (row['type'] != 'action' or publication['adapter'] != 'unified_action128'
            or publication['episode_filter'] != {'data_role': 'training', 'training_eligible': True}
            or publication['window_duration_seconds'] != 2 or publication['window_stride_seconds'] != 2
            or publication['tail_policy'] != 'pad_mask'):
            raise ValueError(f'source {position}: unexpected publication contract')
        raw_root = Path(publication['root'])
        sources.append(SourceSpec(position, row['dataset'], entry['path'], entry['ratio'], raw_root,
                      resolve_path(catalog.parent, raw_root), publication['source_schema_version'],
                      publication['use_state'], manifest, hashlib.sha256(catalog.read_bytes()).hexdigest(),
                      media.get('action_max_row_group_bytes', 256 * 1024**2),
                      media.get('decode_timeout_sec', 300), media.get('video_decode_threads', 1),
                      media.get('reuse_seek_groups', False), data['seed']))
    return sources


def load_episode(match):
    # The explicit path is identified from a live process mapping, not guessed
    # by recursively enumerating episode directories. Key checked below.
    with pa.memory_map(match['cache'], 'r') as mapping:
        reader = pa.ipc.open_file(mapping)
        return reader.get_batch(match['batch']).slice(match['row'], 1).to_pylist()[0]


def records(trace_path):
    rows = []
    with trace_path.open() as f:
        for line in f:
            record = json.loads(line)
            if record.get('rank') != 0 or not record.get('samples'):
                raise ValueError('expected the archived rank0 variable-pack trace')
            rows.append(record)
            if len(rows) == 4:
                break
    if len(rows) != 4:
        raise ValueError('not enough archived microbatches')
    unique = {}
    for row in rows:
        for sample in row['samples']:
            unique.setdefault(sample['source'], sample)
    if set(unique) != {27, 30, 52}:
        raise ValueError('unexpected sampled sources')
    return rows, unique


def make_packs(encoded, sample_traces, length, pack_count):
    order, position, output = (27, 30, 52), 0, []
    while len(output) < pack_count:
        samples, traced, used = [], [], 0
        while True:
            source = order[position % len(order)]
            sample = encoded[source]
            if used + sample.lengths.physical > length:
                if not samples:
                    raise ValueError(f'source {source}: sample exceeds pack budget {length}')
                break
            traced.append(SimpleNamespace(to_record=lambda source=source: sample_traces[source]))
            samples.append(sample)
            used += sample.lengths.physical
            position += 1
        pack = collate_microbatch(tuple(samples), padding_length=length, max_segment_length=length)
        checked = check_pack(pack, SimpleNamespace(samples=traced), length)
        counts = batch_loss_counts(pack)
        output.append((pack, {'sources': [order[(position - len(samples) + i) % 3] for i in range(len(samples))],
                              'valid_tokens': used, 'padding_tokens': pack.padding_tokens,
                              'segment_lengths': list(pack.segment_lengths),
                              'ce': counts.ce, 'mtp': counts.mtp, 'qsa': list(counts.qsa),
                              'image_patches': checked['image_patches']}))
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--matches', type=Path, required=True)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = args.output.open('x', buffering=1)
    reader = None
    context = {'stage': 'setup'}
    try:
        write(out, 'start', scope='one controller CPU rank; 3 real cached windows; no WORLD16 or GPU',
              coverage='subset registry only; no full-loader, gradient, throughput or MFU validation')
        rows, samples = records(args.trace)
        matches = json.loads(args.matches.read_text())
        settings = load_run_settings(Path(__file__).resolve().parents[2] /
                                    'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
        sources = source_subset(settings)
        registry = build_registry(sources)
        reader = WindowReader(sources, registry=registry, cache_dir='')
        encoder = QwenSFTEncoder.from_pretrained(settings.model.hf_path, revision=settings.model.hf_revision,
                    vision_token_budget=256, reserved_answer_tokens=896, max_sequence_length=2048)
        encoder4 = type(encoder)(encoder.processor, None, vision_token_budget=256,
                                 reserved_answer_tokens=896, max_sequence_length=4096)
        encoded2, encoded4 = {}, {}
        for spec in sources:
            context = {'stage': 'window_read', 'source': spec.position}
            sample = samples[spec.position]
            match = matches[str(spec.position)]
            if any(match[k] != sample[k] for k in ('index', 'epoch', 'key')):
                raise ValueError(f'source {spec.position}: traced identity mismatch')
            episode = load_episode(match)
            if episode['episode_index'] != match['episode_index']:
                raise ValueError('cached episode identity changed')
            window = reader.read_window(spec, episode, match['window_index'], epoch=sample['epoch'],
                                        media_policy=settings.data.camera_policy, augment=False)
            if isinstance(window, Drop):
                raise RuntimeError(f'source {spec.position}, window {sample["key"]}: Drop {window.reason}: {window.details}')
            if window.key.digest() != sample['key']:
                raise ValueError(f'source {spec.position}: decoded window identity differs')
            chunk = select_chunk(window.actions, window.loss_mask, window.time_s, seed=settings.data.seed,
                                 source_position=spec.position, episode_index=window.key.episode_index,
                                 window_index=window.key.window_index, epoch=sample['epoch'],
                                 rows_per_chunk=settings.sft.chunk_rows, numeric_scale=settings.sft.numeric_scale)
            if [chunk.row_start, chunk.row_end] != sample['requested_rows']:
                raise ValueError(f'source {spec.position}: requested action chunk changed')
            for budget, target, enc in ((2048, encoded2, encoder), (4096, encoded4, encoder4)):
                context = {'stage': 'encode', 'source': spec.position, 'budget': budget, 'key': sample['key']}
                target[spec.position] = batch = collate_one(enc.encode(window, chunk))
                observed = _batch_trace(batch)
                mismatched = [k for k, value in observed.items() if sample.get(k) != value]
                if mismatched:
                    raise ValueError(f'source {spec.position}, budget {budget}: trace mismatch: {mismatched}')
                write(out, 'sample', source=spec.position, budget=budget, key=sample['key'],
                      sequence_length=batch.lengths.physical, prompt=batch.lengths.prompt,
                      answer=batch.lengths.answer, image_tokens=batch.lengths.image,
                      grid=observed['grid'], trace_hashes_match=True)
        context = {'stage': 'packing', 'budget': 2048}
        packs2 = make_packs(encoded2, samples, 2048, 4)
        context = {'stage': 'packing', 'budget': 4096}
        packs4 = make_packs(encoded4, samples, 4096, 3)
        for index, ((batch, result), reference) in enumerate(zip(packs2, rows, strict=True)):
            observed = _batch_trace(batch)
            fields = ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash', 'grid',
                      'supervised_tokens', 'sequence_length', 'vision_tokens')
            mismatched = [k for k in fields if observed[k] != reference[k]]
            if list(batch.segment_lengths) != reference['segment_lengths'] or batch.padding_tokens != reference['padding_tokens']:
                mismatched.append('packing_boundaries')
            if mismatched:
                raise ValueError(f'2K pack {index}: archived production trace mismatch: {mismatched}')
            write(out, 'pack', budget=2048, pack=index, reference_trace_match=True, **result)
        for index, (_, result) in enumerate(packs4):
            write(out, 'pack', budget=4096, pack=index, **result)
        write(out, 'complete', real_unique_windows=3, packs2k=4, packs4k=3, overflow=0,
              scope='fixed rank0 windows only; no full-loader, gradient, throughput or MFU validation')
    except BaseException as error:
        write(out, 'failure', context=context, error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        if reader is not None:
            reader.close()
        out.close()


if __name__ == '__main__':
    main()
