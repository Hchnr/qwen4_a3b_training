#!/usr/bin/env python3
"""Qualify diagnostic timing only after two successful launcher exits.

The output is not an MFU, checkpoint, completion marker, or model-quality
verdict. It binds a provisional timing candidate to the collected 16-rank
committed trace, router and runtime-audit files, with stable archive hashes.
It does not authenticate a maliciously modified host or run configuration.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile

from flash_next_collect_local_diagnostic import validate_training
from qwen_sft.megatron.flash_next.mfu_runtime import aggregate_rank_records


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'nonfinite {x}')))


def _jsonl(path):
    return [json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'nonfinite {x}')))
            for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _verify_manifest(root, manifest):
    if root.is_symlink() or not root.is_dir():
        raise ValueError('archive root must be a real directory')
    if manifest.get('forbidden') != [] or not isinstance(manifest.get('entries'), list):
        raise ValueError('archive source has forbidden entries or malformed manifest')
    expected = {}
    for item in manifest['entries']:
        rel = item['path']
        pure = PurePosixPath(rel)
        if (not rel or not pure.parts or str(pure) != rel or pure.is_absolute()
                or any(p in ('', '.', '..') for p in pure.parts)
                or rel in expected or type(item['size']) is not int or item['size'] < 0
                or re.fullmatch(r'[0-9a-f]{64}', item['sha256']) is None):
            raise ValueError('invalid or duplicate archive manifest entry')
        expected[rel] = item
    if not expected:
        raise ValueError('archive manifest is empty')
    found = set()
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            if (Path(base)/name).is_symlink():
                raise ValueError('archive contains directory symlink')
        for name in files:
            path = Path(base)/name
            rel = path.relative_to(root).as_posix()
            if rel not in expected or rel in found:
                raise ValueError('archive differs from manifest')
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode) or before.st_size != expected[rel]['size']:
                raise ValueError('archive entry is not the expected regular file')
            flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
            with os.fdopen(os.open(path, flags), 'rb') as stream:
                opened = os.fstat(stream.fileno())
                if (before.st_dev, before.st_ino, before.st_size) != (opened.st_dev, opened.st_ino, opened.st_size):
                    raise ValueError('archive file changed before hashing')
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                after = os.fstat(stream.fileno())
            if ((opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns)
                    != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                    or digest != expected[rel]['sha256']):
                raise ValueError('archive file changed or SHA256 mismatch')
            found.add(rel)
    if found != set(expected):
        raise ValueError('archive omitted manifest file')


def qualify(archive, *, session):
    archive = Path(archive)
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', session) is None:
        raise ValueError('invalid session')
    if (archive/'INCOMPLETE').exists():
        raise ValueError('collection is incomplete')
    validation = _json(archive/'validation.json')
    collection = validation['collection']
    steps, ga, exits = collection['steps'], collection['ga'], collection['exit_codes']
    if validation.get('status') != 'DIAGNOSTIC_COMPLETE' or validation.get('issues') or exits != [0, 0]:
        raise ValueError('both launcher exits and collection must be successful')
    run_dir = Path(collection['run_dir'])
    if any((run_dir/f'diagnostic-node{n}/exit').read_text().strip() != '0' for n in range(2)):
        raise ValueError('current launcher exit evidence is missing or unsuccessful')
    roots = [archive/f'node{n}/training' for n in range(2)]
    for node in range(2):
        for kind in ('training', 'control'):
            _verify_manifest(archive/f'node{node}'/kind, _json(archive/f'node{node}-{kind}-manifest.json'))
    check = validate_training(roots, steps=steps, ga=ga, exit_codes=exits)
    if check['status'] != 'DIAGNOSTIC_COMPLETE':
        raise ValueError(f'fresh 16-rank training validation failed: {check["issues"]}')
    path = roots[0]/'flash_mfu_window'/session/'candidate.json'
    candidate = _json(path)
    if (candidate.get('status') != 'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES'
            or candidate.get('session') != session or candidate.get('world_size') != 16
            or candidate.get('timing_scope') != 'coordinator_monotonic_encloses_all_ranks_and_updates'):
        raise ValueError('invalid or already-finalized timing candidate')
    first, last = candidate['first_iteration'], candidate['last_iteration']
    start, end = candidate['coordinator_start_ns'], candidate['coordinator_end_ns']
    if (any(type(x) is not int for x in (first, last, start, end)) or first < 1 or last - first + 1 < 50
            or last >= steps or start < 0 or end <= start
            or candidate['completed_updates_per_rank'] != last - first + 1):
        raise ValueError('invalid timing window or missing following step')
    snapshot = _json(roots[0]/'run_config.json')
    if (snapshot.get('diagnostic_output_mode') != 'node-local'
            or snapshot.get('diagnostic_mfu') != {'window': [first, last], 'session': session, 'interval': 1}):
        raise ValueError('run snapshot does not bind the timing window and sample interval')
    if (set(archive.rglob('candidate.json')) != {path} or list(archive.rglob('result.json'))):
        raise ValueError('duplicate candidate or unexpected result publication')

    traces, routers = {}, {}
    for rank in range(16):
        root = roots[rank // 8]
        traces[rank] = _jsonl(root/'trace'/f'dp_rank_{rank:05d}.jsonl')
        routers[rank] = _jsonl(root/'router_metrics'/f'dp_rank_{rank:05d}.jsonl')
    per_step = []
    for iteration in range(first, last + 1):
        records = []
        for node in range(2):
            directory = roots[node]/'flash_mfu_runtime'/f'iter_{iteration:07d}'
            files = list(directory.glob('*.json'))
            matches = [re.fullmatch(r'rank_(\d{5})_\d+\.json', path.name) for path in files]
            if (len(files) != 8 or any(match is None for match in matches)
                    or {int(match.group(1)) for match in matches} != set(range(node * 8, (node + 1) * 8))):
                raise ValueError(f'missing, duplicate or foreign runtime file on node={node} iteration={iteration}')
        for rank in range(16):
            directory = roots[rank // 8]/'flash_mfu_runtime'/f'iter_{iteration:07d}'
            paths = list(directory.glob(f'rank_{rank:05d}_*.json'))
            if len(paths) != 1:
                raise ValueError(f'missing or duplicate runtime rank={rank} iteration={iteration}')
            record = _json(paths[0])
            if record.get('router') != routers[rank][iteration - 1]:
                raise ValueError('runtime router record differs from committed router')
            if record.get('gradient_accumulation') != ga or len(record.get('microbatches', [])) != ga:
                raise ValueError('runtime microbatch count differs from run')
            for slot, micro in enumerate(record['microbatches']):
                trace = traces[rank][(iteration - 1) * ga + slot]
                if (micro.get('global_id') != trace['global_id']
                        or micro.get('nonpadding_tokens') != trace['sequence_length']
                        or micro.get('physical_tokens') != trace['physical_sequence_length']
                        or micro.get('supervised_tokens') != trace['supervised_tokens']):
                    raise ValueError('runtime observations differ from committed trace')
            records.append(record)
        summary = aggregate_rank_records(records, iteration=iteration, world_size=16)
        if summary['rank_records'] != 16 or summary['mfu'] is not None:
            raise ValueError('invalid runtime aggregation')
        per_step.append({'iteration': iteration, 'tokens': summary['tokens'], 'missing': summary['missing']})
    # Re-hash all evidence before promotion to detect ordinary concurrent edits.
    for node in range(2):
        for kind in ('training', 'control'):
            _verify_manifest(archive/f'node{node}'/kind, _json(archive/f'node{node}-{kind}-manifest.json'))
    elapsed = (end - start) / 1e9
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('invalid timing')
    return {'status': 'DIAGNOSTIC_TIMING_QUALIFIED_MFU_INCOMPLETE', 'mfu': None,
            'session': session, 'world_size': 16, 'gradient_accumulation': ga,
            'first_iteration': first, 'last_iteration': last, 'completed_updates': last - first + 1,
            'coordinator_start_ns': start, 'coordinator_end_ns': end, 'elapsed_seconds': elapsed,
            'timing_scope': candidate['timing_scope'], 'per_step': per_step,
            'limitations': ['non-resumable diagnostic; production checkpoint/recovery not validated',
                            'MFU FLOP model and sampling overhead not calibrated',
                            'local archive and run metadata are not cryptographic attestation against privileged mutation']}


def publish(archive, *, session):
    archive = Path(archive)
    result = qualify(archive, session=session)
    target = archive/'qualified_timing.json'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=archive, prefix='.timing-', delete=False) as f:
            temporary = f.name
            json.dump(result, f, allow_nan=False, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.link(temporary, target)
        fd = os.open(archive, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temporary:
            os.unlink(temporary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--session', required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.archive, session=args.session), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
