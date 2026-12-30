"""Fail-closed binding of both fresh b759 GA2 preflights; no GPU use."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(paths, shas, *, node, steps, run, checkpoint, training_python, session, audit_not_before_utc, probe_sha, preflight_sha,
          source_sha, proof_sha, audit_sha, node_shas, now_ns=None):
    if node not in (0,1):raise ValueError('invalid local node')
    if type(steps) is not int or steps not in (12,60):raise ValueError('invalid diagnostic horizon')
    local_node=node
    now_ns = time.time_ns() if now_ns is None else now_ns
    rows=[]
    for node in (0,1):
        p=Path(paths[node])
        if p.is_symlink() or not p.is_file() or digest(p)!=shas[node]:
            raise ValueError(f'node{node}: preflight SHA differs')
        row=json.loads(p.read_text())
        if (row.get('node')!=node or row.get('status')!='PASS'
            or row.get('training_authorization') is not False or row.get(f'proof_{steps}')!='PASS'
            or type(row.get('wall_time_ns')) is not int
            or not 0 <= now_ns-row['wall_time_ns'] <= 900*10**9):
            raise ValueError(f'node{node}: preflight status or freshness differs')
        gate=row.get('data_gate',{})
        if (gate.get('status')!='PASS' or gate.get('training_authorization') is not False
            or gate.get('world_size')!=16 or gate.get('sequence_length')!=4096
            or gate.get('ga1_updates')!=60 or gate.get('ga2_updates')!=60
            or gate.get('ga2_packs')!=1920 or gate.get('audit_session')!=session
            or gate.get('audit_not_before_utc')!=audit_not_before_utc):
            raise ValueError(f'node{node}: GA2 data gate differs')
        resources=row.get('resources')
        if not isinstance(resources,list) or len(resources)!=3:
            raise ValueError(f'node{node}: missing fresh device observations')
        for sample in resources:
            gpus=sample.get('gpus',[]) if isinstance(sample,dict) else []
            if (len(gpus)!=8 or {g.get('index') for g in gpus}!=set(range(8))
                or any('H100' not in g.get('name','') or g.get('memory_total_mib',0)<79000
                       or not 0 <= g.get('memory_used_mib',999) <= 3
                       or g.get('utilization_percent')!=0 for g in gpus)):
                raise ValueError(f'node{node}: device preflight differs')
        uuids=[tuple(g.get('uuid') for g in sorted(sample['gpus'],key=lambda g:g['index']))
               for sample in resources]
        if (any(not isinstance(u,str) or not u.startswith('GPU-') for u in uuids[0])
            or len(set(uuids[0]))!=8 or any(u!=uuids[0] for u in uuids)):
            raise ValueError(f'node{node}: unstable GPU identity')
        rows.append(row)
    if set(uuids for uuids in [g['uuid'] for g in rows[0]['resources'][0]['gpus']]) & set(
            g['uuid'] for g in rows[1]['resources'][0]['gpus']):
        raise ValueError('duplicate GPU identity across nodes')
    ident=rows[0].get('identity')
    if not isinstance(ident,dict) or ident!=rows[1].get('identity'):
        raise ValueError('preflight identity differs across nodes')
    required={'mode':'native4k_ga2_b759_ce64_no_save_v1','run':str(run),
              'manifest_sha256':source_sha,'proof_sha256':proof_sha,'audit_source_sha256':audit_sha,
              'checkpoint':str(checkpoint),'training_python':str(training_python),'session':session,
              'audit_session':session,'audit_not_before_utc':audit_not_before_utc,
              'probe_sha256':probe_sha,'preflight_sha256':preflight_sha,
              'reference_node0_sha256':node_shas['ga1'][0],'reference_node1_sha256':node_shas['ga1'][1],
              'candidate_node0_sha256':node_shas['ga2'][0],'candidate_node1_sha256':node_shas['ga2'][1],
              'ce_chunk_tokens':64,'head_recompute':True,'mfu_interval':1,
              'allocator_boundary_mode':'reclaim','steps':steps,'sequence_length':4096,'ga':2,
              'probe_first':60 if steps==60 else 9,'probe_last':60 if steps==60 else 11,
              'mfu_window':'10:59' if steps==60 else None}
    if any(ident.get(k)!=v for k,v in required.items()) or not session:
        raise ValueError('preflight runtime identity differs')
    canonical_sha=[hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                   for row in rows]
    for marker in (0,1):
        path=Path(run)/f'diagnostic-admission-node{marker}.ok'
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'marker{marker}: missing authenticated admission')
        admission=json.loads(path.read_text())
        if (admission.get('node')!=local_node or admission.get('status')!='AUTHENTICATED_BOTH_PREFLIGHTS'
            or admission.get('identity')!=ident or admission.get('local_preflight_sha256')!=canonical_sha[local_node]
            or admission.get('peer_preflight_sha256')!=canonical_sha[1-local_node]):
            raise ValueError(f'marker{marker}: authenticated admission does not bind preflights')
    return {'status':'PASS','world_size':16,'training_authorization':False,'scope':'fresh source/proof/data/resource identity'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--node',type=int,choices=(0,1),required=True)
    p.add_argument('--steps',type=int,choices=(12,60),required=True)
    for name in ('preflight0','preflight1','preflight0-sha256','preflight1-sha256','run','checkpoint',
                 'training-python','session','audit-not-before-utc','probe-sha256','preflight-sha256','source-sha256',
                 'proof-sha256','audit-sha256','ga1-node0-sha256','ga1-node1-sha256',
                 'ga2-node0-sha256','ga2-node1-sha256'):
        p.add_argument('--'+name,required=True)
    a=p.parse_args()
    shas={phase:[getattr(a,f'{phase}_node{node}_sha256') for node in (0,1)] for phase in ('ga1','ga2')}
    result=check([a.preflight0,a.preflight1],[a.preflight0_sha256,a.preflight1_sha256],node=a.node,steps=a.steps,run=a.run,
                 checkpoint=a.checkpoint,training_python=a.training_python,session=a.session,
                 audit_not_before_utc=a.audit_not_before_utc,
                 probe_sha=a.probe_sha256,preflight_sha=a.preflight_sha256,
                 source_sha=a.source_sha256,proof_sha=a.proof_sha256,audit_sha=a.audit_sha256,node_shas=shas)
    print(json.dumps(result,sort_keys=True))

if __name__=='__main__':main()
