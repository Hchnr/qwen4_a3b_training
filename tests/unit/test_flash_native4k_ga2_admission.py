import hashlib
from datetime import datetime, timedelta, timezone
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/flash_native4k'))
import ga2_admission as gate
import compare_2k_ga2_admission as compare_2k
import native4k_admission

NOW=datetime.now(timezone.utc)
SESSION='ga2-unit-session-1234567890'
NOT_BEFORE=(NOW-timedelta(minutes=1)).isoformat()


def fresh_check(*args):
    return gate.check(*args,session=SESSION,not_before=NOT_BEFORE)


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
                         'sequence_length': 4096,'audit_session':SESSION,'audit_started_utc':NOW.isoformat()}]
                for step in range(60):
                    packs = []
                    for micro in range(ga):
                        n = step * ga + micro
                        sample = {'key': str(n), 'sequence_length': 8, 'skips': [],
                                  'rank':rank,'source':27,'global_id':n,'epoch':0,'position':n,
                                  'index':n,'worker':0,'chunk':0,
                                  'grid': [[1, 2, 2]], 'vision_tokens': 1, 'supervised_tokens': 2,
                                  **{field: 'a' * 64 for field in
                                     ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash')}}
                        packs.append({'samples': [sample], 'segment_lengths': [8, 4088],
                                      'valid_tokens': 8, 'padding_tokens': 4088,
                                      'ce': 2, 'mtp': 2, 'sample_mtp_counts':[2],
                                      'image_patches':4, 'qsa': [5] * 12 + [4]})
                    rows.append({'event': 'update', 'step': step + 1, 'packs': packs,
                                 'global_counts': [32 * ga, 32 * ga] + [80 * ga] * 12 + [64 * ga]})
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
    result = fresh_check(*args)
    assert result['ga2_packs'] == 1920 and not result['training_authorization']
    assert result['reference_2k_alignment']=='NOT_TESTED'
    rewrite(audit, shas, lambda rows: rows[1]['global_counts'].__setitem__(0, 1))
    with pytest.raises(ValueError, match='global denominator mismatch'):
        fresh_check(audit, target, source, shas)


@pytest.mark.parametrize('mutation, expected', [
    (lambda r: r[0].__setitem__('steps', 59), 'identity or geometry'),
    (lambda r: r[1]['packs'][0]['samples'][0].__setitem__('mask_hash', 'b' * 64), 'pack stream differs'),
    (lambda r: r[1]['packs'][0].__setitem__('padding_tokens', 0), 'pack or sample geometry'),
    (lambda r: r[1]['packs'][0].__setitem__('qsa', [1] * 13), '13 QSA'),
    (lambda r: r[1]['packs'][0]['samples'][0].__setitem__('grid', []), 'image geometry'),
    (lambda r: r[1]['packs'][0].__setitem__('sample_mtp_counts', [9]), 'CE/MTP'),
    (lambda r: r[1]['packs'][0]['samples'][0].__setitem__('rank', 5), 'sample rank'),
    (lambda r: r[0].__setitem__('audit_session', 'other-session-1234567890'), 'session mismatch'),
    (lambda r: r[0].__setitem__('audit_started_utc', '2020-01-01T00:00:00+00:00'), 'fresh session window'),
    (lambda r: r[0].__setitem__('audit_started_utc', '2050-01-01T00:00:00+00:00'), 'fresh session window'),
    (lambda r: r.pop(), 'incomplete or failed'),
])
def test_incomplete_or_changed_pack_is_rejected(tmp_path, mutation, expected):
    audit, target, source, shas = make_bundle(tmp_path)
    rewrite(audit, shas, mutation)
    with pytest.raises(ValueError, match=expected):
        fresh_check(audit, target, source, shas)


def test_2k_to_4k_compares_sample_order_not_pack_geometry(tmp_path):
    audit,target,source,shas=make_bundle(tmp_path)
    base_shas=[]
    for node in (0,1):
        root=audit/'reference'/f'node{node}'
        (root/'results').mkdir(parents=True);(root/'exit').write_text('0\n')
        for rank in range(node*8,node*8+8):
            ga2_rows=[json.loads(line) for line in (audit/'ga2'/f'node{node}'/'results'/f'rank{rank:02d}.jsonl').read_text().splitlines()]
            stream=[p for row in ga2_rows[1:-1] for p in row['packs']]
            rows=[{'event':'start','rank':rank,'world_size':16,'ga':4,'steps':4,
                   'settings_fingerprint':native4k_admission.FINGERPRINTS['reference'],'sequence_length':2048,
                   'audit_session':SESSION,'audit_started_utc':NOW.isoformat()}]
            for step in range(4):
                packs=stream[step*4:step*4+4]
                for pack in packs:pack['segment_lengths']=[8,2040];pack['padding_tokens']=2040
                rows.append({'event':'update','step':step+1,'packs':packs,
                             'global_counts':[128,128]+[320]*12+[256]})
            rows.append({'event':'complete','rank':rank,'steps':4})
            (root/'results'/f'rank{rank:02d}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        paths=['./exit']+[f'./results/rank{rank:02d}.jsonl' for rank in range(node*8,node*8+8)]
        base_shas.append(manifest(root,paths,audit/f'reference-node{node}-manifest.sha256'))
    result=compare_2k.check(audit,audit,target,source,source,base_shas,shas,session=SESSION,not_before=NOT_BEFORE)
    assert result['status']=='PASS' and all(r['common_samples']==16 for r in result['ranks'])
    assert all(r['samples_4k_ga2']==120 for r in result['ranks'])
    path=audit/'reference/node0/results/rank00.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    rows[1]['packs'][1]['samples'][0]['input_ids_hash']='b'*64
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    files=['./exit']+[f'./results/rank{rank:02d}.jsonl' for rank in range(8)]
    base_shas[0]=manifest(audit/'reference/node0',files,audit/'reference-node0-manifest.sha256')
    with pytest.raises(ValueError,match='sample prefix differs'):
        compare_2k.check(audit,audit,target,source,source,base_shas,shas,session=SESSION,not_before=NOT_BEFORE)
