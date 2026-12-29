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
    """Verify original audit and exactly the pinned CE plus final-gate diff."""
    source = audit / 'source'
    entries = manifest(source / 'source.sha256', expected_sha)
    changed = 'src/qwen_sft/megatron/flash_next/vl_model.py'
    added = 'src/qwen_sft/megatron/flash_next/chunked_ce.py'
    train = 'src/qwen_sft/train.py'
    original_train_sha = '2321ebc7682d3b71fbc49faab49c05189efb3d05ccb231c6f3fd3eefb20d898f'
    target_train_sha = '9c053158d20fad1ede87e030f05804d300cd086dbcf0a92c2a97857e11cd8017'
    original_sha = 'e0d3bc8cdddbec0e4223aa56a2ac2519337029289f622b3c0f589ff5a887626c'
    changed_sha = 'cabe44909ccd885dd8ee9de08b8e506c484e5c9a6b5fba70318c52b7f9f1a9db'
    added_sha = '347da2dfa3032c9d6af1b88421f9ba99c02e59ef86fd078641a523b0fe5b6ca0'
    final_added = 'src/qwen_sft/megatron/flash_next/exit_gate.py'
    final_added_sha = '83b3188efbaac3551d9f55a5784d400b665dfad94741335529db4686f30111a6'
    pinned_changes = {
        'src/qwen_sft/megatron/callbacks.py': (
            '3f805839248d82cd3430ea54386c3efd59f824169cbe072f00977d1b143be4f3',
            '1e0074f0b99cc2f30d28721ef861d752e5539b50ac83dc7e149e1003befc8880'),
        'src/qwen_sft/megatron/flash_next/mfu_window.py': (
            'b6f92a28c6110fc4c5809de93189b939fb8923a99fbe87d5ff1cc9bcd7c12eef',
            '75482cfb743d6d8ed04c376c8781712ab0da42400b4e6b84caf921659f75cf64'),
        'src/qwen_sft/megatron/flash_next/memory_diagnostic.py': (
            'c859643cd82d80c1e130cf1fad5c45d3e02accf34bcbbc543da4b04b91bdef31',
            '2f716a41306bf28e59b2f6214e3d0e88b742feb76243353efca5f682c911755e'),
    }
    required = set()
    for subtree, suffix in (('configs', '.toml'), ('src/qwen_sft', '.py')):
        names = tree_names(source, subtree, suffix)
        expected_target = names | ({added, final_added} if subtree == 'src/qwen_sft' else set())
        if not names or expected_target != tree_names(target, subtree, suffix):
            raise ValueError(f'source file set differs: {subtree}')
        required.update(names)
    required.add('tools/flash_native4k/audit_data.py')
    if (not required.issubset(entries) or entries.get(changed) != original_sha
        or entries.get(train) != original_train_sha or added in entries or final_added in entries
        or any(entries.get(path) != original for path, (original, _) in pinned_changes.items())):
        raise ValueError('source manifest lacks audited source or has wrong pinned CE baseline')
    for rel in required:
        source_path, target_path = source / rel, target / rel
        expected_target = (changed_sha if rel == changed else target_train_sha if rel == train
                           else pinned_changes[rel][1] if rel in pinned_changes else entries[rel])
        if (source_path.is_symlink() or not source_path.is_file() or digest(source_path) != entries[rel]
            or target_path.is_symlink() or not target_path.is_file() or digest(target_path) != expected_target):
            raise ValueError(f'audit/target source differs: {rel}')
    p = target / added
    if p.is_symlink() or not p.is_file() or digest(p) != added_sha:
        raise ValueError('candidate chunked CE source differs from pinned patch')
    p = target / final_added
    if p.is_symlink() or not p.is_file() or digest(p) != final_added_sha:
        raise ValueError('candidate final-gate source differs from pinned patch')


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
