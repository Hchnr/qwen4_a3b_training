"""Export selected OMP diagnostic evidence without sample IDs, PIDs or credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile


FIELDS = ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash', 'grid',
          'segment_lengths', 'sequence_length', 'physical_sequence_length',
          'padding_tokens', 'supervised_tokens', 'vision_tokens', 'source',
          'index', 'epoch', 'position', 'chunk', 'samples')
TRACE = ('rank', 'iteration', 'global_id', 'optimizer_step', 'grid', 'segment_lengths',
         'sequence_length', 'physical_sequence_length', 'padding_tokens', 'supervised_tokens',
         'vision_tokens', 'vision_forwards')
EVENT = ('wall_time_ns', 'rank', 'phase', 'allocated_bytes', 'cgroup_memory_current_bytes',
         'peak_staging_bytes', 'updated_bytes', 'optimizer_group', 'diagnostic_omp_requested',
         'diagnostic_omp_actual', 'loading', 'pageable_master', 'staging_bytes', 'pinned')
FORBIDDEN = {'pid', 'hostname', 'host', 'source', 'index', 'path', 'sample', 'samples',
             'password', 'secret', 'token', 'authorization', 'credential', 'input_ids_hash',
             'labels_hash', 'mask_hash', 'pixels_hash'}


def check_safe(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in FORBIDDEN:
                raise ValueError('unexpected sensitive key in evidence')
            check_safe(child)
    elif isinstance(value, list):
        for child in value:
            check_safe(child)
    elif isinstance(value, str) and re.search(r'(?i)(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])', value):
        raise ValueError('unexpected credential-shaped string in evidence')


def as_jsonl(rows):
    return b''.join((json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
                    for row in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node', type=int, choices=(0, 1), required=True)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--expected-threads', type=int, choices=(2, 8), default=8)
    args = p.parse_args()
    control = args.control
    if not control.is_absolute() or not control.resolve().is_relative_to('/tmp'):
        raise ValueError('control must be node-local')
    guard = json.loads((control / 'guard-config.json').read_text())
    module_args = guard['module_args']
    positions = [i for i, value in enumerate(module_args) if value == '--out']
    configs = [i for i, value in enumerate(module_args) if value == '--config']
    if len(positions) != 1 or len(configs) != 1:
        raise ValueError('missing diagnostic paths')
    training = Path(module_args[positions[0] + 1]).resolve(strict=True)
    config = Path(module_args[configs[0] + 1]).resolve(strict=True)
    if not training.is_relative_to('/tmp') or not config.is_relative_to('/tmp'):
        raise ValueError('diagnostic paths are not node-local')
    root = next(x for x in config.parents if (x / 'source.sha256').is_file())
    files = {}
    for rank in range(args.node * 8, args.node * 8 + 8):
        name = f'dp_rank_{rank:05d}.jsonl'
        original = [json.loads(x) for x in (training / 'trace' / name).read_text().splitlines()]
        clean = []
        for row in original:
            if any(key not in row for key in FIELDS + TRACE):
                raise ValueError('trace missing required fields')
            canonical = json.dumps({key: row[key] for key in FIELDS}, sort_keys=True,
                                   separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
            result = {key: row[key] for key in TRACE}
            result['samples'] = [{key: sample[key] for key in ('sequence_length', 'grid', 'vision_tokens')}
                                 for sample in row['samples']]
            result['input_fingerprint_sha256'] = hashlib.sha256(canonical).hexdigest()
            clean.append(result)
        files[f'trace/{name}'] = as_jsonl(clean)
        router = [json.loads(x) for x in (training / 'router_metrics' / name).read_text().splitlines()]
        for row in router:
            check_safe(row)
        files[f'router_metrics/{name}'] = as_jsonl(router)
    for path in (training / 'flash_mfu_runtime').rglob('*.json'):
        record = json.loads(path.read_text())
        check_safe(record)
        files['flash_mfu_runtime/' + str(path.relative_to(training / 'flash_mfu_runtime'))] = (
            json.dumps(record, sort_keys=True, allow_nan=False) + '\n').encode()
    thread_counts = {}
    for path in (training / 'cpu_optimizer_events').glob('*.jsonl'):
        rows = [{key: row[key] for key in EVENT if key in row}
                for row in (json.loads(line) for line in path.read_text().splitlines())]
        for row in rows:
            check_safe(row)
            if row.get('phase') == 'bucket_updates_start':
                if (row.get('diagnostic_omp_requested') != args.expected_threads or
                        row.get('diagnostic_omp_actual') != args.expected_threads):
                    raise ValueError('optimizer thread event does not match requested experiment')
                rank = row.get('rank')
                if type(rank) is not int or not args.node * 8 <= rank < args.node * 8 + 8:
                    raise ValueError('optimizer event rank outside node')
                thread_counts[rank] = thread_counts.get(rank, 0) + 1
        files['cpu_optimizer_events/' + path.name] = as_jsonl(rows)
    if set(thread_counts) != set(range(args.node * 8, args.node * 8 + 8)):
        raise ValueError('optimizer thread events do not cover all local ranks')
    for name, keys in (('supervisor.jsonl', ('monotonic_ns', 'reason', 'status', 'wall_time_ns')),
                       ('progress.jsonl', ('monotonic_seconds', 'idle_seconds', 'io_delta', 'status', 'wall_time_ns'))):
        rows = [{k: row[k] for k in keys if k in row}
                for row in (json.loads(line) for line in (control / name).read_text().splitlines())]
        for row in rows:
            check_safe(row)
        files['monitor/' + name] = as_jsonl(rows)
    exit_file = root / f'diagnostic-node{args.node}/exit'
    code = int(exit_file.read_text().strip())
    files['launcher-exit.json'] = (json.dumps({'node': args.node, 'exit_code': code}) + '\n').encode()
    files['source-manifest-sha256.txt'] = (hashlib.sha256((root / 'source.sha256').read_bytes()).hexdigest() + '\n').encode()
    files['README.txt'] = (b'Trace rows retain geometry and a per-record input fingerprint; sample identities, '
                           b'raw hashes and parameter probes are removed. Optimizer and monitor records omit PIDs.\n')
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w:gz') as tar:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o600
            tar.addfile(info, io.BytesIO(data))


if __name__ == '__main__':
    main()
