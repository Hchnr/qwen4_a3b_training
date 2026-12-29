#!/usr/bin/env python3
"""Fail-closed binding for real WORLD16 2K/4K CPU data audits.

Does not prove gradients, GPU memory capacity, runtime correctness or authorize
training. Source snapshots and audited records are compared byte-for-byte.
"""
import argparse
import hashlib
import json
from pathlib import Path

FINGERPRINTS = {
    'reference': '3ff089dd20b9476879b7b55d7d1939a521477ede2bbcce4308bd110e1e84a780',
    'candidate': '5f82e1f9e7b836287576ef53f2d62dd5c6c82e3d254f0e1fbcae08a041802a7d',
}
GEOMETRY = {'reference': (2048, 4), 'candidate': (4096, 1)}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError(f'manifest SHA mismatch: {path.name}')
    entries = {}
    for line in path.read_text().splitlines():
        sha, sep, name = line.partition('  ')
        rel = Path(name)
        if (not sep or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)
            or rel.is_absolute() or '..' in rel.parts or name in entries):
            raise ValueError(f'unsafe or duplicate manifest entry: {name}')
        entries[name] = sha
    if not entries:
        raise ValueError('empty manifest')
    return entries


def verify_files(root, entries):
    for name, sha in entries.items():
        p = root / name
        if p.is_symlink() or not p.is_file() or digest(p) != sha:
            raise ValueError(f'manifest content differs: {name}')


def tree_names(root, path, suffix):
    base = root / path
    if not base.is_dir() or base.is_symlink():
        raise ValueError(f'missing source subtree: {path}')
    return {str(p.relative_to(root)) for p in base.rglob(f'*{suffix}') if p.is_file() and not p.is_symlink()}


def verify_source(audit, target, expected_sha):
    """Verify the complete original data audit and exactly one CE patch.

    This gate permits only the pinned CE plus OMP diagnostic diff. All other Python and
    TOML source files remain byte-identical to the original 4K audit.
    """
    source = audit / 'source'
    entries = manifest(source / 'source.sha256', expected_sha)
    changed = 'src/qwen_sft/megatron/flash_next/vl_model.py'
    added = 'src/qwen_sft/megatron/flash_next/chunked_ce.py'
    train = 'src/qwen_sft/train.py'
    bucket = 'src/qwen_sft/megatron/flash_next/bucketed_cpu_adamw.py'
    added_omp = 'src/qwen_sft/megatron/flash_next/diagnostic_threads.py'
    original_bucket_sha = 'e9d585069d85d882df3ba895710da01b3ee6f5194486171630cbb1ba4734cf40'
    target_bucket_sha = 'f6cb9aeaf05132e19926f6110980fe1fb571773321e5d3db693ab91213900208'
    added_omp_sha = 'f3d6260493fb91b861846d9173b9d757adb3150d34e805bf1132fa6e36f039e3'
    original_train_sha = '2321ebc7682d3b71fbc49faab49c05189efb3d05ccb231c6f3fd3eefb20d898f'
    target_train_sha = '25ef3a57ecb380a97afca8eee60b2b25f34cff4af082eadfdada6e1ab12e48de'
    original_sha = 'e0d3bc8cdddbec0e4223aa56a2ac2519337029289f622b3c0f589ff5a887626c'
    changed_sha = 'cabe44909ccd885dd8ee9de08b8e506c484e5c9a6b5fba70318c52b7f9f1a9db'
    added_sha = '347da2dfa3032c9d6af1b88421f9ba99c02e59ef86fd078641a523b0fe5b6ca0'
    required = set()
    for subtree, suffix in (('configs', '.toml'), ('src/qwen_sft', '.py')):
        names = tree_names(source, subtree, suffix)
        expected_target = names | ({added, added_omp} if subtree == 'src/qwen_sft' else set())
        if not names or expected_target != tree_names(target, subtree, suffix):
            raise ValueError(f'source file set differs: {subtree}')
        required.update(names)
    required.add('tools/flash_native4k/audit_data.py')
    if (not required.issubset(entries) or entries.get(changed) != original_sha
        or entries.get(train) != original_train_sha or entries.get(bucket) != original_bucket_sha
        or added in entries or added_omp in entries):
        raise ValueError('source manifest lacks audited source or has wrong pinned CE baseline')
    for rel in required:
        source_path, target_path = source / rel, target / rel
        expected_target = (changed_sha if rel == changed else target_train_sha if rel == train
                           else target_bucket_sha if rel == bucket else entries[rel])
        if (source_path.is_symlink() or not source_path.is_file() or digest(source_path) != entries[rel]
            or target_path.is_symlink() or not target_path.is_file() or digest(target_path) != expected_target):
            raise ValueError(f'audit/target source differs: {rel}')
    p = target / added
    if p.is_symlink() or not p.is_file() or digest(p) != added_sha:
        raise ValueError('candidate chunked CE source differs from pinned patch')
    p = target / added_omp
    if p.is_symlink() or not p.is_file() or digest(p) != added_omp_sha:
        raise ValueError('candidate OMP source differs from pinned patch')


def load_node(audit, phase, node, expected_sha):
    root = audit / phase / f'node{node}'
    entries = manifest(audit / f'{phase}-node{node}-manifest.sha256', expected_sha)
    required = {'./exit'} | {f'./results/rank{rank:02d}.jsonl' for rank in range(node * 8, node * 8 + 8)}
    if not required.issubset(entries):
        raise ValueError(f'{phase} node{node}: missing required audit records')
    verify_files(root, entries)
    if (root / 'exit').read_text().strip() != '0':
        raise ValueError(f'{phase} node{node}: audit process failed')
    return root


def read_rank(root, phase, rank):
    seq, ga = GEOMETRY[phase]
    rows = [json.loads(line) for line in (root / 'results' / f'rank{rank:02d}.jsonl').read_text().splitlines()]
    if not rows or rows[0].get('event') != 'start':
        raise ValueError(f'{phase} rank{rank}: missing start')
    start = rows[0]
    if (start.get('rank') != rank or start.get('world_size') != 16 or start.get('ga') != ga
        or start.get('sequence_length') != seq or start.get('settings_fingerprint') != FINGERPRINTS[phase]
        or type(start.get('steps')) is not int or not 4 <= start['steps'] <= 32):
        raise ValueError(f'{phase} rank{rank}: audit identity or geometry mismatch')
    if rows[-1] != {'event': 'complete', 'rank': rank, 'steps': start['steps']}:
        raise ValueError(f'{phase} rank{rank}: incomplete or failed audit')
    updates = rows[1:-1]
    if len(updates) != start['steps']:
        raise ValueError(f'{phase} rank{rank}: update count differs')
    samples = []
    for step, update in enumerate(updates, 1):
        if update.get('event') != 'update' or update.get('step') != step or len(update.get('packs', [])) != ga:
            raise ValueError(f'{phase} rank{rank}: update sequence differs')
        if len(update.get('global_counts', [])) != 15:
            raise ValueError(f'{phase} rank{rank}: denominator shape differs')
        for pack in update['packs']:
            packed = pack['samples']
            lengths = pack['segment_lengths']
            if (not packed or any(type(n) is not int or n < 1 for n in lengths)
                or type(pack['padding_tokens']) is not int or pack['padding_tokens'] < 0
                or any(s.get('skips') for s in packed)
                or any(type(s.get('sequence_length')) is not int or s['sequence_length'] < 1 for s in packed)
                or lengths[:len(packed)] != [s['sequence_length'] for s in packed]
                or sum(lengths) != seq or sum(s['sequence_length'] for s in packed) != pack['valid_tokens']
                or pack['valid_tokens'] + pack['padding_tokens'] != seq
                or len(pack['qsa']) != 13):
                raise ValueError(f'{phase} rank{rank}: pack or sample geometry differs')
            for s in packed:
                for field in ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash'):
                    h = s.get(field)
                    if not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h):
                        raise ValueError(f'{phase} rank{rank}: missing sample content hash')
            samples.extend(packed)
    return start, updates, samples


def check(audit, target, source_sha, node_shas):
    verify_source(audit, target, source_sha)
    phases = {}
    for phase in GEOMETRY:
        roots = [load_node(audit, phase, n, node_shas[phase][n]) for n in (0, 1)]
        ranks = [read_rank(roots[r // 8], phase, r) for r in range(16)]
        steps = ranks[0][0]['steps']
        if any(x[0]['steps'] != steps for x in ranks):
            raise ValueError(f'{phase}: ranks disagree on steps')
        for i in range(steps):
            sums = [0] * 15
            for _, updates, _ in ranks:
                for pack in updates[i]['packs']:
                    for j, value in enumerate([pack['ce'], pack['mtp'], *pack['qsa']]):
                        if type(value) is not int or value < 0:
                            raise ValueError(f'{phase}: invalid denominator')
                        sums[j] += value
            if sums[0] <= 0 or any(item[1][i]['global_counts'] != sums for item in ranks):
                raise ValueError(f'{phase}: global denominator mismatch')
        phases[phase] = ranks
    prefixes = []
    for rank in range(16):
        a, b = phases['reference'][rank][2], phases['candidate'][rank][2]
        n = min(len(a), len(b))
        if n < 3 or a[:n] != b[:n]:
            raise ValueError(f'rank{rank}: real sample prefix mismatch or too short')
        prefixes.append(n)
    return {'status': 'PASS', 'world_size': 16, 'min_common_samples_per_rank': min(prefixes),
            'scope': 'real-data prefix, packed samples and loss denominators only',
            'gradient_equivalence': 'NOT_TESTED', 'gpu_memory': 'NOT_TESTED', 'training_authorization': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--audit-root', type=Path, required=True)
    p.add_argument('--target-root', type=Path, required=True)
    p.add_argument('--source-sha256', required=True)
    for phase in GEOMETRY:
        for node in (0, 1):
            p.add_argument(f'--{phase}-node{node}-sha256', required=True)
    a = p.parse_args()
    shas = {phase: [getattr(a, f'{phase}_node{node}_sha256') for node in (0, 1)] for phase in GEOMETRY}
    print(json.dumps(check(a.audit_root, a.target_root, a.source_sha256, shas), sort_keys=True))


if __name__ == '__main__':
    main()
