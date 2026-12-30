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
CANDIDATE_FINGERPRINTS = {'original': FINGERPRINTS['candidate'], 'supervised2048': '99536fb2121ccd4855df21fd999702f0094b481304120b5c9f4626005e827e0c'}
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
    source = audit / 'source'
    entries = manifest(source / 'source.sha256', expected_sha)
    required = set()
    for subtree, suffix in (('configs', '.toml'), ('src/qwen_sft', '.py')):
        names = tree_names(source, subtree, suffix)
        if not names or names != tree_names(target, subtree, suffix):
            raise ValueError(f'source file set differs: {subtree}')
        required.update(names)
    required.add('tools/flash_native4k/audit_data.py')
    if not required.issubset(entries):
        raise ValueError('source manifest lacks audited training or data code')
    for rel in required:
        for root in (source, target):
            p = root / rel
            if p.is_symlink() or not p.is_file() or digest(p) != entries[rel]:
                raise ValueError(f'audit/target source differs: {rel}')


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


def read_rank(root, phase, rank, candidate_variant="original", *, geometry=None,
              fingerprint=None, exact_steps=None):
    expected_fingerprint = fingerprint or (FINGERPRINTS[phase] if phase == "reference" else CANDIDATE_FINGERPRINTS[candidate_variant])
    seq, ga = geometry or GEOMETRY[phase]
    rows = [json.loads(line) for line in (root / 'results' / f'rank{rank:02d}.jsonl').read_text().splitlines()]
    if not rows or rows[0].get('event') != 'start':
        raise ValueError(f'{phase} rank{rank}: missing start')
    start = rows[0]
    if (start.get('rank') != rank or start.get('world_size') != 16 or start.get('ga') != ga
        or start.get('sequence_length') != seq or start.get('settings_fingerprint') != expected_fingerprint
        or type(start.get('steps')) is not int
        or (start['steps'] != exact_steps if exact_steps is not None else not 4 <= start['steps'] <= 32)):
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


def check(audit, target, source_sha, node_shas, candidate_variant="original"):
    if candidate_variant not in CANDIDATE_FINGERPRINTS:
        raise ValueError("unknown candidate variant")
    verify_source(audit, target, source_sha)
    phases = {}
    for phase in GEOMETRY:
        roots = [load_node(audit, phase, n, node_shas[phase][n]) for n in (0, 1)]
        ranks = [read_rank(roots[r // 8], phase, r, candidate_variant) for r in range(16)]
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
    p.add_argument('--candidate-variant', choices=tuple(CANDIDATE_FINGERPRINTS), default='original')
    p.add_argument('--audit-root', type=Path, required=True)
    p.add_argument('--target-root', type=Path, required=True)
    p.add_argument('--source-sha256', required=True)
    for phase in GEOMETRY:
        for node in (0, 1):
            p.add_argument(f'--{phase}-node{node}-sha256', required=True)
    a = p.parse_args()
    shas = {phase: [getattr(a, f'{phase}_node{node}_sha256') for node in (0, 1)] for phase in GEOMETRY}
    print(json.dumps(check(a.audit_root, a.target_root, a.source_sha256, shas, a.candidate_variant), sort_keys=True))


if __name__ == '__main__':
    main()
