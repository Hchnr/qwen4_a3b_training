"""Aggregate sequence-budget packing from the redacted OMP8 diagnostic archive.

Only saved per-sample lengths are used. The program prints no sample or rank
identifiers and never truncates samples. It is an offline packing simulation,
not a measurement of the actual loader, GPU memory, training speed, or MFU.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import tarfile


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _lengths(archive: Path, first: int, last: int, ga: int) -> tuple[list[list[int]], int]:
    result = []
    physical_sequences = 0
    with tarfile.open(archive, 'r:gz') as outer:
        for node in range(2):
            name = f'flash-omp8-final-redacted/node{node}.tar.gz'
            source = outer.extractfile(name)
            if source is None:
                raise ValueError('missing node archive')
            with tarfile.open(fileobj=io.BytesIO(source.read()), mode='r:gz') as inner:
                for rank in range(node * 8, node * 8 + 8):
                    source = inner.extractfile(f'trace/dp_rank_{rank:05d}.jsonl')
                    if source is None:
                        raise ValueError('missing rank trace')
                    records = []
                    for line in source:
                        record = json.loads(line)
                        if first <= record['iteration'] <= last:
                            records.append(record)
                    records.sort(key=lambda row: row['global_id'])
                    expected = list(range((first - 1) * ga, last * ga))
                    if [row['global_id'] for row in records] != expected:
                        raise ValueError('incomplete, repeated or out-of-order microbatch slots')
                    lengths = []
                    for row in records:
                        if (row['rank'] != rank or row['optimizer_step'] != row['iteration']
                                or row['iteration'] != row['global_id'] // ga + 1):
                            raise ValueError('rank, step or microbatch mismatch')
                        physical = row['physical_sequence_length']
                        samples = row['samples']
                        if (type(physical) is not int or physical <= 0 or not isinstance(samples, list)
                                or not samples):
                            raise ValueError('invalid sequence geometry')
                        values = [sample['sequence_length'] for sample in samples]
                        if (type(row['sequence_length']) is not int or row['sequence_length'] <= 0
                                or type(row['padding_tokens']) is not int or row['padding_tokens'] < 0
                                or any(type(value) is not int or value <= 0 for value in values)
                                or sum(values) != row['sequence_length']
                                or row['sequence_length'] + row['padding_tokens'] != physical):
                            raise ValueError('invalid sample or padding geometry')
                        lengths.extend(values)
                    physical_sequences += len(records)
                    result.append(lengths)
    if len(result) != 16:
        raise ValueError('expected two nodes and 16 ranks')
    return result, physical_sequences


def _simulate(ranks: list[list[int]], budget: int) -> dict:
    if type(budget) is not int or budget <= 0:
        raise ValueError('budget must be positive')
    packs = []
    for samples in ranks:
        used = count = 0
        for length in samples:
            if length > budget:
                raise ValueError('sample exceeds budget; simulation never truncates')
            if count and used + length > budget:
                packs.append((used, count))
                used = count = 0
            used += length
            count += 1
        if count:
            packs.append((used, count))
    if not packs:
        raise ValueError('no packs')
    total = sum(used for used, _ in packs)
    return {'budget': budget, 'packs': len(packs), 'nonpadding_tokens': total,
            'physical_tokens': len(packs) * budget,
            'nonpadding_fraction': total / (len(packs) * budget),
            'mean_samples_per_pack': sum(count for _, count in packs) / len(packs),
            'median_nonpadding_tokens_per_pack': statistics.median(used for used, _ in packs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--first', type=int, default=10)
    parser.add_argument('--last', type=int, default=59)
    parser.add_argument('--ga', type=int, default=4)
    parser.add_argument('--budgets', type=int, nargs='+', default=[2048, 4096, 8192, 16384])
    args = parser.parse_args()
    if args.first < 1 or args.last < args.first or args.ga < 1 or len(set(args.budgets)) != len(args.budgets):
        parser.error('invalid iteration range, accumulation, or duplicate budgets')
    ranks, physical_sequences = _lengths(args.archive, args.first, args.last, args.ga)
    result = {'archive_sha256': _sha256(args.archive), 'first': args.first, 'last': args.last,
              'world_size': len(ranks), 'ga': args.ga, 'original_packs': physical_sequences,
              'samples': sum(map(len, ranks)), 'maximum_sample_tokens': max(map(max, ranks)),
              'simulation': [_simulate(ranks, budget) for budget in args.budgets],
              'method': 'rank-local greedy sequential packing, retain final partial pack; no truncation',
              'limits': 'fixed repeated samples; not measured loader, memory, throughput, or MFU'}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
