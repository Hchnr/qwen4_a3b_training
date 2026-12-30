"""Compare two Flash-Next rank-trace windows without emitting sample identities.

Each input directory must contain one dp_rank_XXXXX.jsonl per rank. Every
selected rank/iteration must contain exactly the configured GA microbatches.
Input, label, mask and image
hashes, geometry, and the ordered underlying sample metadata are compared via
one SHA-256 per record; sample contents and identities are never printed.
"""
import argparse
import hashlib
import json
from pathlib import Path


FIELDS = ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash', 'grid',
          'segment_lengths', 'sequence_length', 'physical_sequence_length',
          'padding_tokens', 'supervised_tokens', 'vision_tokens', 'source',
          'index', 'epoch', 'position', 'chunk', 'samples')


def read_window(directory, *, first, last, world, ga=1):
    if not 1 <= first <= last or world < 1 or ga < 1:
        raise ValueError('invalid requested window')
    result = {}
    for rank in range(world):
        path = Path(directory) / f'dp_rank_{rank:05d}.jsonl'
        for line in path.read_text().splitlines():
            row = json.loads(line)
            step = row.get('iteration')
            if not isinstance(step, int) or not first <= step <= last:
                continue
            global_id = row.get('global_id')
            key = (rank, step, global_id)
            if (type(global_id) is not int or not (step - 1) * ga <= global_id < step * ga
                    or key in result or row.get('rank') != rank or row.get('optimizer_step') != step):
                raise ValueError(f'duplicate or invalid rank/step/microbatch: {key}')
            if any(field not in row for field in FIELDS):
                raise ValueError(f'missing comparison fields: {key}')
            raw = json.dumps({field: row[field] for field in FIELDS}, sort_keys=True,
                             separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
            result[key] = hashlib.sha256(raw).hexdigest()
    if len(result) != (last - first + 1) * world * ga:
        raise ValueError('incomplete rank/step coverage')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--world', type=int, default=16)
    parser.add_argument('--ga', type=int, default=1)
    args = parser.parse_args()
    baseline = read_window(args.baseline, first=args.first, last=args.last, world=args.world, ga=args.ga)
    candidate = read_window(args.candidate, first=args.first, last=args.last, world=args.world, ga=args.ga)
    differences = [{'rank': rank, 'iteration': step, 'global_id': micro} for rank, step, micro in baseline
                   if baseline[(rank, step, micro)] != candidate[(rank, step, micro)]]
    print(json.dumps({'status': 'PASS' if not differences else 'DIFFERENT', 'records': len(baseline),
                      'differences': differences, 'first': args.first, 'last': args.last}, sort_keys=True))
    return int(bool(differences))


if __name__ == '__main__':
    raise SystemExit(main())
