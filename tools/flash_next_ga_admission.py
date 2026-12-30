"""Read-only GA data evidence gate. Resource/proof/gradient gates remain separate."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def manifest(root, name, expected_sha):
    file = root / name
    if digest(file) != expected_sha:
        raise ValueError(f'{name} manifest SHA differs from explicitly pinned value')
    entries = {}
    for line in file.read_text().splitlines():
        want, sep, relative = line.partition('  ')
        if not sep or len(want) != 64 or any(c not in '0123456789abcdef' for c in want):
            raise ValueError('invalid manifest line')
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts or relative in entries:
            raise ValueError('unsafe or duplicate manifest entry')
        entries[relative] = want
    return entries


def verify_manifest_tree(root, entries):
    for relative, want in entries.items():
        path = root / relative
        if path.is_symlink() or not path.is_file() or digest(path) != want:
            raise ValueError(f'audit file differs from manifest: {relative}')


def compare_tree(audit, target, relative, source_entries):
    left, right = audit / relative, target / relative
    if left.is_file():
        files = [left]
    else:
        suffix = '.toml' if relative == 'configs' else '.py'
        files = sorted(path for path in left.rglob(f'*{suffix}') if path.is_file() and not path.is_symlink())
        if not files:
            raise ValueError(f'empty audit source tree: {relative}')
        target_names = {path.relative_to(right) for path in right.rglob(f'*{suffix}')
                        if path.is_file() and not path.is_symlink()}
        if target_names != {path.relative_to(left) for path in files}:
            raise ValueError(f'target tree files differ: {relative}')
    for source in files:
        rel = source.relative_to(audit)
        dest = target / rel
        if source_entries.get(str(rel)) != digest(source) or dest.is_symlink() or not dest.is_file() or digest(dest) != digest(source):
            raise ValueError(f'target or source snapshot differs: {rel}')


def validate_records(root):
    records = {}
    for rank in range(16):
        data = root / f'node{rank // 8}/results'
        complete = json.loads((data / f'rank{rank:02d}-complete.json').read_text())
        if complete != {'rank': rank, 'world_size': 16, 'ga': [1, 2, 4, 8, 16],
                        'prefix_batches': 16, 'gradient_equivalence': 'NOT_TESTED'}:
            raise ValueError(f'rank {rank} audit completion differs')
        baseline = None
        for ga in (1, 2, 4, 8, 16):
            steps = [json.loads(line) for line in (data / f'rank{rank:02d}-ga{ga}.jsonl').read_text().splitlines()]
            if len(steps) != 16 // ga or any(r['step'] != i + 1 or r['ga'] != ga
                                             or len(r['prefix']) != ga for i, r in enumerate(steps)):
                raise ValueError('GA audit geometry differs')
            prefix = [batch for step in steps for batch in step['prefix']]
            if baseline is None:
                baseline = prefix
            if prefix != baseline:
                raise ValueError('GA input prefix differs')
            records[rank, ga] = steps
    for ga in (1, 2, 4, 8, 16):
        for step in range(16 // ga):
            expected = [sum(batch['counts'][i] for rank in range(16)
                            for batch in records[rank, ga][step]['prefix']) for i in range(15)]
            if any(records[rank, ga][step]['global_counts'] != expected for rank in range(16)):
                raise ValueError('GA global denominator differs')
    if [(root / f'node{n}/exit').read_text().strip() for n in (0, 1)] != ['0', '0']:
        raise ValueError('GA data audit node did not exit successfully')


def check(root, target, source_sha, node_shas, ga):
    source_entries = manifest(root, 'source.sha256', source_sha)
    if source_entries.get('probe.py') != digest(root / 'probe.py'):
        raise ValueError('audited probe differs from source manifest')
    for node in (0, 1):
        entries = manifest(root, f'node{node}-manifest.sha256', node_shas[node])
        required = {'./exit'}
        for rank in range(node * 8, node * 8 + 8):
            required.add(f'./results/rank{rank:02d}-complete.json')
            required.update(f'./results/rank{rank:02d}-ga{acc}.jsonl' for acc in (1, 2, 4, 8, 16))
        if not required.issubset(entries):
            raise ValueError('GA evidence missing from node manifest')
        verify_manifest_tree(root / f'node{node}', entries)
    for relative in ('configs', 'src/qwen_sft/data', 'src/qwen_sft/sft',
                     'src/qwen_sft/config.py', 'src/qwen_sft/assets.py',
                     'src/qwen_sft/megatron/flash_next/update_batch.py'):
        compare_tree(root, target, relative, source_entries)
    validate_records(root)
    return {'status': 'PASS', 'ga': ga, 'world_size': 16,
            'scope': 'input identity and loss counts only',
            'gradient_equivalence': 'NOT_TESTED', 'training_authorization': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--target-root', type=Path, required=True)
    parser.add_argument('--source-manifest-sha256', required=True)
    parser.add_argument('--node0-manifest-sha256', required=True)
    parser.add_argument('--node1-manifest-sha256', required=True)
    parser.add_argument('--ga', type=int, choices=(1, 2, 4, 8, 16), required=True)
    args = parser.parse_args()
    result = check(args.audit_root, args.target_root, args.source_manifest_sha256,
                   [args.node0_manifest_sha256, args.node1_manifest_sha256], args.ga)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
