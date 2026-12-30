import hashlib
import json
from pathlib import Path
import time
import socket
from concurrent.futures import ThreadPoolExecutor

import pytest

from tools.flash_native4k.ga2_preflight_gate import check
from tools.flash_native4k.flash_next_preflight_admission import run as authenticate


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def admissions(paths,shas,run,node=0):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(path.read_text()) for path in paths]
    canonical=[hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest() for row in rows]
    record={'node':node,'status':'AUTHENTICATED_BOTH_PREFLIGHTS','identity':rows[node]['identity'],
            'local_preflight_sha256':canonical[node],'peer_preflight_sha256':canonical[1-node]}
    for marker in (0,1):
        (run/f'diagnostic-admission-node{marker}.ok').write_text(json.dumps(record))


def fixture(tmp,steps=12):
    now=time.time_ns(); run=str(tmp/'run');checkpoint=str(tmp/'checkpoint')
    env={'node':0,'steps':steps,'run':run,'checkpoint':checkpoint,'training_python':'/tmp/python','session':'ga2-unit-session-1234567890',
         'audit_not_before_utc':'2020-01-01T00:00:00+00:00',
         'source_sha':'a'*64,'proof_sha':'b'*64,'audit_sha':'c'*64,
         'probe_sha':'d'*64,'preflight_sha':'e'*64,
         'node_shas':{'ga1':['1'*64,'2'*64],'ga2':['3'*64,'4'*64]},'now_ns':now}
    identity={'mode':'native4k_ga2_b759_ce64_no_save_v1','run':run,'checkpoint':checkpoint,
        'training_python':'/tmp/python','session':'ga2-unit-session-1234567890','manifest_sha256':env['source_sha'],
        'audit_session':env['session'],'audit_not_before_utc':env['audit_not_before_utc'],
        'proof_sha256':env['proof_sha'],'audit_source_sha256':env['audit_sha'],
        'probe_sha256':env['probe_sha'],'preflight_sha256':env['preflight_sha'],
        'reference_node0_sha256':'1'*64,'reference_node1_sha256':'2'*64,
        'candidate_node0_sha256':'3'*64,'candidate_node1_sha256':'4'*64,
        'ce_chunk_tokens':64,'head_recompute':True,'mfu_interval':1,
        'allocator_boundary_mode':'reclaim','steps':steps,'sequence_length':4096,'ga':2,
        'probe_first':60 if steps==60 else 9,'probe_last':60 if steps==60 else 11,
        'mfu_window':'10:59' if steps==60 else None}
    paths=[]
    for node in (0,1):
        gpus=[{'index':i,'uuid':f'GPU-{node}-{i}','name':'H100 HBM3',
               'memory_used_mib':0,'memory_total_mib':81559,'utilization_percent':0} for i in range(8)]
        row={'node':node,'status':'PASS','training_authorization':False,f'proof_{steps}':'PASS',
             'wall_time_ns':now,'identity':identity,
             'data_gate':{'status':'PASS','training_authorization':False,'world_size':16,
                          'sequence_length':4096,'ga1_updates':60,'ga2_updates':60,'ga2_packs':1920,
                          'audit_session':env['session'],'audit_not_before_utc':env['audit_not_before_utc']},
             'resources':[{'gpus':gpus} for _ in range(3)]}
        path=tmp/f'preflight{node}.json';path.write_text(json.dumps(row));paths.append(path)
    shas=[sha(p) for p in paths];admissions(paths,shas,run)
    return paths,shas,env


def alter(paths,shas,node,callback):
    row=json.loads(paths[node].read_text());callback(row)
    paths[node].write_text(json.dumps(row));shas[node]=sha(paths[node])


def test_complete_matched_preflight_is_data_only(tmp_path):
    paths,shas,kw=fixture(tmp_path)
    assert check(paths,shas,**kw)=={'status':'PASS','world_size':16,'training_authorization':False,
                                  'scope':'fresh source/proof/data/resource identity'}


def test_60_step_preflight_cannot_reuse_12_step_evidence(tmp_path):
    paths,shas,kw=fixture(tmp_path)
    kw['steps']=60
    with pytest.raises(ValueError,match='status or freshness'):check(paths,shas,**kw)


def test_60_step_preflight_requires_exact_window_and_proof(tmp_path):
    paths,shas,kw=fixture(tmp_path,steps=60)
    assert check(paths,shas,**kw)['status']=='PASS'
    alter(paths,shas,1,lambda row:row['identity'].__setitem__('mfu_window','9:58'))
    with pytest.raises(ValueError,match='identity differs'):check(paths,shas,**kw)


@pytest.mark.parametrize('change,match',[
    (lambda r:r.__setitem__('status','FAIL'),'status or freshness'),
    (lambda r:r.__setitem__('wall_time_ns',0),'status or freshness'),
    (lambda r:r['data_gate'].__setitem__('ga2_packs',1919),'data gate differs'),
    (lambda r:r['data_gate'].__setitem__('audit_session','other-session-12345678'),'data gate differs'),
    (lambda r:r['data_gate'].__setitem__('audit_not_before_utc','2019-01-01T00:00:00+00:00'),'data gate differs'),
    (lambda r:r['identity'].__setitem__('ga',1),'identity differs'),
    (lambda r:r['resources'][0]['gpus'][0].__setitem__('memory_used_mib',4),'device preflight differs'),
    (lambda r:r['resources'][0]['gpus'][0].__setitem__('uuid','GPU-0-0'),'unstable GPU identity'),
])
def test_changed_or_stale_preflight_fails_closed(tmp_path,change,match):
    paths,shas,kw=fixture(tmp_path);alter(paths,shas,1,change)
    with pytest.raises(ValueError,match=match):check(paths,shas,**kw)


def test_preflight_digest_and_expected_identity_are_bound(tmp_path):
    paths,shas,kw=fixture(tmp_path);shas[1]='0'*64
    with pytest.raises(ValueError,match='preflight SHA differs'):check(paths,shas,**kw)
    shas[1]=sha(paths[1]);kw['proof_sha']='f'*64
    with pytest.raises(ValueError,match='runtime identity differs'):check(paths,shas,**kw)


def test_duplicate_gpu_across_nodes_fails(tmp_path):
    paths,shas,kw=fixture(tmp_path)
    def duplicate(row):
        for sample in row['resources']:
            sample['gpus'][0]['uuid']='GPU-0-0'
    alter(paths,shas,1,duplicate)
    with pytest.raises(ValueError,match='duplicate GPU identity'):check(paths,shas,**kw)


def test_old_or_unbound_admission_fails(tmp_path):
    paths,shas,kw=fixture(tmp_path)
    marker=Path(kw['run'])/'diagnostic-admission-node0.ok'
    row=json.loads(marker.read_text());row['peer_preflight_sha256']='0'*64
    marker.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='authenticated admission does not bind'):
        check(paths,shas,**kw)


def test_real_two_node_admission_binds_canonical_preflight(tmp_path):
    paths,shas,kw=fixture(tmp_path)
    local=Path(kw['run']);peer=tmp_path/'peer';peer.mkdir()
    for node in (0,1):(local/f'diagnostic-admission-node{node}.ok').unlink()
    reports=[json.loads(p.read_text()) for p in paths]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    address=('127.0.0.1',port);token=bytes.fromhex('a'*64)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(authenticate,0,address,token,reports[0],local,5),
                 pool.submit(authenticate,1,address,token,reports[1],peer,5)]
        for future in futures:assert future.result(timeout=8)['status']=='AUTHENTICATED_BOTH_PREFLIGHTS'
    assert check(paths,shas,**kw)['status']=='PASS'
    for i in (0,1):
        (local/f'diagnostic-admission-node{i}.ok').write_bytes((peer/f'diagnostic-admission-node{i}.ok').read_bytes())
    kw['node']=1
    assert check(paths,shas,**kw)['status']=='PASS'


def test_mismatched_peer_token_never_creates_admission(tmp_path):
    paths,shas,kw=fixture(tmp_path)
    local=Path(kw['run']);peer=tmp_path/'peer';peer.mkdir()
    for node in (0,1):(local/f'diagnostic-admission-node{node}.ok').unlink()
    reports=[json.loads(p.read_text()) for p in paths]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    address=('127.0.0.1',port)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(authenticate,0,address,bytes.fromhex('a'*64),reports[0],local,2),
                 pool.submit(authenticate,1,address,bytes.fromhex('b'*64),reports[1],peer,2)]
        for future in futures:
            with pytest.raises(Exception):future.result(timeout=5)
    assert not list(local.glob('diagnostic-admission-*.ok'))
    assert not list(peer.glob('diagnostic-admission-*.ok'))
