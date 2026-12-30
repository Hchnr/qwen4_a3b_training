import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/flash_native4k'))
import ga2_admission as gate


def manifest(root, paths, dest):
    dest.write_text(''.join(f'{hashlib.sha256((root / p).read_bytes()).hexdigest()}  {p}\n'
                            for p in sorted(paths)))
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def make_bundle(tmp):
    audit, target = tmp / 'audit', tmp / 'target'
    names = ('configs/run/test.toml', 'src/qwen_sft/train.py', 'tools/flash_native4k/audit_data.py')
    for root in (audit / 'source', target):
        for name in names:
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(name)
    source = manifest(audit / 'source', names, audit / 'source/source.sha256')
    shas = {}
    for phase, ga in (('ga1', 1), ('ga2', 2)):
        shas[phase] = []
        for node in (0, 1):
            root = audit / phase / f'node{node}'
            (root / 'results').mkdir(parents=True)
            (root / 'exit').write_text('0\n')
            for rank in range(node * 8, node * 8 + 8):
                rows = [{'event': 'start', 'rank': rank, 'world_size': 16, 'ga': ga,
                         'settings_fingerprint': gate.FINGERPRINTS[phase], 'steps': 60,
                         'sequence_length': 4096}]
                for step in range(60):
                    packs = []
                    for micro in range(ga):
                        n = step * ga + micro
                        sample = {'key': str(n), 'sequence_length': 1, 'skips': [],
                                  **{field: 'a' * 64 for field in
                                     ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash')}}
                        packs.append({'samples': [sample], 'segment_lengths': [1, 4095],
                                      'valid_tokens': 1, 'padding_tokens': 4095,
                                      'ce': 1, 'mtp': 1, 'qsa': [1] * 13})
                    rows.append({'event': 'update', 'step': step + 1, 'packs': packs,
                                 'global_counts': [16 * ga] * 15})
                rows.append({'event': 'complete', 'rank': rank, 'steps': 60})
                (root / f'results/rank{rank:02d}.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in rows))
            files = ['./exit'] + [f'./results/rank{rank:02d}.jsonl' for rank in range(node * 8, node * 8 + 8)]
            shas[phase].append(manifest(root, files, audit / f'{phase}-node{node}-manifest.sha256'))
    return audit, target, source, shas


def rewrite(audit, shas, rowchange):
    root = audit / 'ga2/node0'
    path = root / 'results/rank00.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rowchange(rows)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    files = ['./exit'] + [f'./results/rank{rank:02d}.jsonl' for rank in range(8)]
    shas['ga2'][0] = manifest(root, files, audit / 'ga2-node0-manifest.sha256')


def test_complete_60_step_audit_and_fail_closed_mutations(tmp_path):
    args = make_bundle(tmp_path)
    audit, target, source, shas = args
    result = gate.check(*args)
    assert result['ga2_packs'] == 1920 and not result['training_authorization']
    rewrite(audit, shas, lambda rows: rows[1]['global_counts'].__setitem__(0, 1))
    with pytest.raises(ValueError, match='global denominator mismatch'):
        gate.check(audit, target, source, shas)


@pytest.mark.parametrize('mutation, expected', [
    (lambda r: r[0].__setitem__('steps', 59), 'identity or geometry'),
    (lambda r: r[1]['packs'][0]['samples'][0].__setitem__('mask_hash', 'b' * 64), 'pack stream differs'),
    (lambda r: r[1]['packs'][0].__setitem__('padding_tokens', 0), 'pack or sample geometry'),
    (lambda r: r.pop(), 'incomplete or failed'),
])
def test_incomplete_or_changed_pack_is_rejected(tmp_path, mutation, expected):
    audit, target, source, shas = make_bundle(tmp_path)
    rewrite(audit, shas, mutation)
    with pytest.raises(ValueError, match=expected):
        gate.check(audit, target, source, shas)
