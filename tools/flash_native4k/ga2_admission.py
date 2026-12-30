#!/usr/bin/env python3
"""Source-bound 4K GA1/GA2 data gate, 60 updates each. Never launches training."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

from native4k_admission import load_node, read_rank, verify_source

FINGERPRINTS = {
    'ga1': '5f82e1f9e7b836287576ef53f2d62dd5c6c82e3d254f0e1fbcae08a041802a7d',
    'ga2': '55957cd38fb5a31d0709038c9d27306fd5185b136ca76780e5571f86209ffa02',
}


def validate_pack(pack, rank):
    """Independently recheck per-sample visual geometry and loss counts."""
    samples=pack['samples']
    sample_mtp=pack.get('sample_mtp_counts')
    if not isinstance(sample_mtp,list) or len(sample_mtp)!=len(samples):
        raise ValueError('missing per-sample MTP counts')
    ce=mtp=patches=trunk=mtp_qsa=0
    for sample,local_mtp in zip(samples,sample_mtp,strict=True):
        if (sample.get('rank')!=rank or sample.get('source') not in (27,30,52)
                or not isinstance(sample.get('key'),str) or not sample['key']
                or any(type(sample.get(k)) is not int or sample[k]<0
                       for k in ('global_id','epoch','position','index','worker','chunk'))
                or sample.get('skips')!=[]):
            raise ValueError('sample rank, source or identity differs')
        grid=sample.get('grid');n=sample['sequence_length'];supervised=sample.get('supervised_tokens')
        if (not isinstance(grid,list) or len(grid)!=1 or not isinstance(grid[0],list) or len(grid[0])!=3
                or any(type(x) is not int for x in grid[0])):
            raise ValueError('sample missing Action58 image geometry')
        t,h,w=grid[0]
        if (t!=1 or h<=0 or w<=0 or h%2 or w%2 or sample.get('vision_tokens')!=t*h*w//4):
            raise ValueError('sample image grid or visual token count differs')
        if (type(supervised) is not int or not 0<=supervised<=n or type(local_mtp) is not int
                or not max(0,supervised-1)<=local_mtp<=supervised):
            raise ValueError('sample CE/MTP count differs')
        ce+=supervised;mtp+=local_mtp;patches+=t*h*w
        trunk+=max(0,n-3);mtp_qsa+=max(0,n-4)
    if (pack.get('ce')!=ce or pack.get('mtp')!=mtp or pack.get('image_patches')!=patches
            or pack.get('qsa')!=[trunk]*12+[mtp_qsa]):
        raise ValueError('pack CE/MTP/13 QSA/image counts differ from source samples')


def check_freshness(start,session,not_before,*,now=None):
    if (not isinstance(session,str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{15,127}',session) is None
            or start.get('audit_session')!=session):
        raise ValueError('audit session mismatch or invalid session identifier')
    def utc(value):
        try:result=datetime.fromisoformat(value.replace('Z','+00:00'))
        except (AttributeError,ValueError):raise ValueError('invalid audit UTC timestamp') from None
        if result.tzinfo is None or result.utcoffset()!=timedelta(0):
            raise ValueError('audit timestamp must include UTC offset')
        return result
    first=utc(not_before);started=utc(start.get('audit_started_utc'))
    current=now if now is not None else datetime.now(timezone.utc)
    if started<first or first>current or started>current+timedelta(seconds=120):
        raise ValueError('audit time outside the authorized fresh session window')
    return started.isoformat()


def check(audit, target, source_sha, node_shas, *, session, not_before):
    verify_source(audit, target, source_sha)
    phases = {};started_times=[]
    for phase, ga in (('ga1', 1), ('ga2', 2)):
        roots = [load_node(audit, phase, node, node_shas[phase][node]) for node in (0, 1)]
        ranks = [read_rank(roots[rank // 8], 'candidate', rank, geometry=(4096, ga),
                           fingerprint=FINGERPRINTS[phase], exact_steps=60) for rank in range(16)]
        for start,_,_ in ranks:
            started_times.append(check_freshness(start,session,not_before))
        for step in range(60):
            expected = [0] * 15
            for rank,(_, updates, _) in enumerate(ranks):
                for pack in updates[step]['packs']:
                    validate_pack(pack,rank)
                    for index, value in enumerate([pack['ce'], pack['mtp'], *pack['qsa']]):
                        if type(value) is not int or value < 0:
                            raise ValueError(f'{phase}: invalid denominator')
                        expected[index] += value
            if expected[0] <= 0 or any(rank[1][step]['global_counts'] != expected for rank in ranks):
                raise ValueError(f'{phase} step{step + 1}: global denominator mismatch')
        phases[phase] = ranks

    for rank in range(16):
        packs = [[pack for update in phases[phase][rank][1] for pack in update['packs']]
                 for phase in ('ga1', 'ga2')]
        if len(packs[0]) != 60 or len(packs[1]) != 120 or packs[0] != packs[1][:60]:
            raise ValueError(f'rank{rank}: 4K GA1/GA2 common pack stream differs')
    return {'status': 'PASS', 'world_size': 16, 'sequence_length': 4096,
            'ga1_updates': 60, 'ga2_updates': 60, 'ga2_packs': 1920,
            'compared_common_packs_per_rank': 60,
            'scope': 'source-bound real-data packs, common prefix and loss denominators',
            'audit_session':session,'audit_not_before_utc':not_before,
            'rank_audit_started_utc_min':min(started_times),'rank_audit_started_utc_max':max(started_times),
            'reference_2k_alignment': 'NOT_TESTED',
            'gradient_equivalence': 'NOT_TESTED', 'gpu_memory': 'NOT_TESTED',
            'training_authorization': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--target-root', type=Path, required=True)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--audit-session', required=True)
    parser.add_argument('--audit-not-before-utc', required=True)
    for phase in ('ga1', 'ga2'):
        for node in (0, 1):
            parser.add_argument(f'--{phase}-node{node}-sha256', required=True)
    args = parser.parse_args()
    shas = {phase: [getattr(args, f'{phase}_node{node}_sha256') for node in (0, 1)]
            for phase in ('ga1', 'ga2')}
    print(json.dumps(check(args.audit_root, args.target_root, args.source_sha256, shas,
                           session=args.audit_session,not_before=args.audit_not_before_utc), sort_keys=True))


if __name__ == '__main__':
    main()
