"""Local synthetic gate integration: never starts a GPU trainer or real proof."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

ROOT=Path(__file__).resolve().parents[2]
TOOL=ROOT/'tools/flash_native4k'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


fixture_module=load('test_ga2_audit_fixture',ROOT/'tests/unit/test_flash_native4k_ga2_admission.py')
preflight_fixture=load('test_ga2_preflight_fixture',ROOT/'tests/unit/test_flash_b759_ga2_preflight.py')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run_fixture(tmp,steps=12):
    audit,run,audit_sha,node_shas=fixture_module.make_bundle(tmp)
    conf='configs/run/flash_next_16gpu_native4k_ga2_diagnostic.toml'
    for root in (run,audit/'source'):
        path=root/conf;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('synthetic GA2 config\n')
    files=('configs/run/test.toml',conf,'src/qwen_sft/train.py','tools/flash_native4k/audit_data.py')
    audit_sha=fixture_module.manifest(audit/'source',files,audit/'source/source.sha256')
    (run/'tools').mkdir(exist_ok=True)
    for name in ('flash_next_perf_probe.py','allocator_boundary.py','allocator_patch_pinned.py',
                 'flash_next_teardown_guard.py','flash_next_teardown_supervisor.py',
                 'flash_next_overlap_gpu_observer.py','flash_next_terminal_evidence.py',
                 'flash_next_subreap_diagnostic.py','flash_next_diagnostic_subreaper.py',
                 'flash_next_headce_preflight.py','flash_next_preflight_admission.py',
                 'flash_next_ga2_window.py','flash_next_ga2_acceptance.py'):
        shutil.copyfile(TOOL/name,run/'tools'/name)
    for name in ('ga2_admission.py','native4k_admission.py','ga2_preflight_gate.py'):
        shutil.copyfile(TOOL/name,run/name)
    # The test proves the gates proceed to this simulated failing proof only;
    # no real model, shared-disk proof or GPU is loaded.
    (run/'proof-check.py').write_text('import sys\nprint("synthetic proof stopped")\nsys.exit(42)\n')
    launcher=(TOOL/'train_node.sh').read_text().replace(
        '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python',
        sys.executable)
    (run/'train_node.sh').write_text(launcher)
    names=[p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file() and p.name!='source.sha256' and not p.name.endswith('.ok')]
    source_sha=fixture_module.manifest(run,names,run/'source.sha256')
    checkpoint=tmp/'checkpoint';checkpoint.mkdir()
    proof=tmp/'proof.json';proof.write_text('{}')
    perf=tmp/'perf-output';(perf/'teardown').mkdir(parents=True);(perf/'allocator').mkdir()
    for p in (perf,perf/'teardown',perf/'allocator'):p.chmod(0o700)
    paths,pre_sha,kw=preflight_fixture.fixture(tmp,steps=steps)
    changes={'run':str(run),'checkpoint':str(checkpoint),'training_python':sys.executable,
             'manifest_sha256':source_sha,'proof_sha256':sha(proof),'audit_source_sha256':audit_sha,
             'reference_node0_sha256':node_shas['ga1'][0],'reference_node1_sha256':node_shas['ga1'][1],
             'candidate_node0_sha256':node_shas['ga2'][0],'candidate_node1_sha256':node_shas['ga2'][1],
             'probe_sha256':sha(run/'tools/flash_next_perf_probe.py'),
             'preflight_sha256':sha(run/'tools/flash_next_headce_preflight.py')}
    for node in (0,1):
        data=json.loads(paths[node].read_text());data['identity'].update(changes)
        data['identity']['audit_not_before_utc']=fixture_module.NOT_BEFORE
        data['data_gate']['audit_not_before_utc']=fixture_module.NOT_BEFORE
        data['wall_time_ns']=time.time_ns();paths[node].write_text(json.dumps(data));pre_sha[node]=sha(paths[node])
    preflight_fixture.admissions(paths,pre_sha,run)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','FLASH_PERF_OUTPUT':str(perf),
         'FLASH_ALLOCATOR_OUTPUT':str(perf/'allocator'),'FLASH_PERF_FIRST':'9','FLASH_PERF_LAST':'11',
         'FLASH_PERF_NVTX':'0','FLASH_PERF_TEARDOWN':'1','FLASH_ALLOCATOR_BOUNDARY_MODE':'reclaim',
         'QWEN_FLASH_HEAD_RECOMPUTE':'1','QWEN_FLASH_CE_CHUNK_TOKENS':'64','QWEN_FLASH_MFU_INTERVAL':'1',
         'QWEN_FLASH_B759_MANIFEST_SHA256':source_sha,'QWEN_FLASH_B759_PROOF_SHA256':sha(proof),
         'QWEN_FLASH_GA2_AUDIT_ROOT':str(audit),'QWEN_FLASH_GA2_SOURCE_SHA256':audit_sha,
         'QWEN_FLASH_B759_SESSION':'ga2-unit-session-1234567890',
         'QWEN_FLASH_AUDIT_SESSION':'ga2-unit-session-1234567890',
         'QWEN_FLASH_AUDIT_NOT_BEFORE_UTC':fixture_module.NOT_BEFORE,
         'QWEN_FLASH_B759_PREFLIGHT0':str(paths[0]),'QWEN_FLASH_B759_PREFLIGHT1':str(paths[1]),
         'QWEN_FLASH_B759_PREFLIGHT0_SHA256':pre_sha[0],'QWEN_FLASH_B759_PREFLIGHT1_SHA256':pre_sha[1]}
    for phase in ('ga1','ga2'):
        for node in (0,1):env[f'QWEN_FLASH_GA2_{phase.upper()}_NODE{node}_SHA256']=node_shas[phase][node]
    if steps==60:
        env.update(QWEN_FLASH_MFU_WINDOW='10:59',QWEN_FLASH_MFU_SESSION='ga2-unit-session-1234567890',
                   FLASH_PERF_FIRST='60',FLASH_PERF_LAST='60')
    else:
        env.pop('QWEN_FLASH_MFU_WINDOW',None);env.pop('QWEN_FLASH_MFU_SESSION',None)
    token=hashlib.sha256(str(tmp).encode()).hexdigest()
    command=['/bin/bash',str(run/'train_node.sh'),str(run),'0','diagnostic','39077',str(checkpoint),
             str(proof),conf,token,str(steps)]
    return run,env,command


def test_matched_gates_reach_synthetic_proof_and_do_not_start_gpu(tmp_path):
    run,env,command=run_fixture(tmp_path)
    parent=[sys.executable,str(run/'tools/flash_next_subreap_diagnostic.py'),
            '--output',str(tmp_path/'outer.log'),'--result',str(tmp_path/'subreaper.json'),
            '--timeout-seconds','30','--',*command]
    result=subprocess.run(parent,env=env,capture_output=True,text=True,timeout=40)
    assert result.returncode==2
    node=run/'diagnostic-node0'
    assert json.loads((node/'native4k-ga2-data-admission.json').read_text())['status']=='PASS'
    assert json.loads((node/'native4k-ga2-preflight-admission.json').read_text())['status']=='PASS'
    assert 'synthetic proof stopped' in (node/'native4k-ga2-proof.log').read_text()
    assert not (node/'started-utc').exists()
    assert json.loads((tmp_path/'subreaper.json').read_text())['exit_code']==2


def test_60_step_matched_gates_reach_synthetic_proof_without_gpu(tmp_path):
    run,env,command=run_fixture(tmp_path,steps=60)
    parent=[sys.executable,str(run/'tools/flash_next_subreap_diagnostic.py'),
            '--output',str(tmp_path/'outer.log'),'--result',str(tmp_path/'subreaper.json'),
            '--timeout-seconds','30','--',*command]
    result=subprocess.run(parent,env=env,capture_output=True,text=True,timeout=40)
    assert result.returncode==2
    node=run/'diagnostic-node0'
    assert json.loads((node/'native4k-ga2-data-admission.json').read_text())['status']=='PASS'
    assert json.loads((node/'native4k-ga2-preflight-admission.json').read_text())['status']=='PASS'
    assert 'synthetic proof stopped' in (node/'native4k-ga2-proof.log').read_text()
    assert not (node/'started-utc').exists()


@pytest.mark.parametrize('steps,key,value',[
    (60,'QWEN_FLASH_MFU_WINDOW','9:58'),(60,'QWEN_FLASH_MFU_SESSION','wrong'),
    (12,'QWEN_FLASH_MFU_WINDOW','10:59'),
])
def test_wrong_window_aborts_before_training(tmp_path,steps,key,value):
    run,env,command=run_fixture(tmp_path,steps=steps);env[key]=value
    parent=[sys.executable,str(run/'tools/flash_next_subreap_diagnostic.py'),
            '--output',str(tmp_path/'outer.log'),'--result',str(tmp_path/'subreaper.json'),
            '--timeout-seconds','30','--',*command]
    result=subprocess.run(parent,env=env,capture_output=True,text=True,timeout=40)
    assert result.returncode==2 and 'MFU window' in (tmp_path/'outer.log').read_text()
    assert not (run/'diagnostic-node0/started-utc').exists()


def test_cannot_authorize_60_with_12_step_preflight(tmp_path):
    run,env,command=run_fixture(tmp_path,steps=12)
    command[-1]='60'
    env.update(QWEN_FLASH_MFU_WINDOW='10:59',QWEN_FLASH_MFU_SESSION=env['QWEN_FLASH_B759_SESSION'],
               FLASH_PERF_FIRST='60',FLASH_PERF_LAST='60')
    parent=[sys.executable,str(run/'tools/flash_next_subreap_diagnostic.py'),
            '--output',str(tmp_path/'outer.log'),'--result',str(tmp_path/'subreaper.json'),
            '--timeout-seconds','30','--',*command]
    result=subprocess.run(parent,env=env,capture_output=True,text=True,timeout=40)
    assert result.returncode==2 and 'native4k GA2 preflight gate failed' in (tmp_path/'outer.log').read_text()
    assert not (run/'diagnostic-node0/started-utc').exists()


def test_synthetic_successful_proof_reaches_monitor_and_fails_closed(tmp_path):
    run,env,command=run_fixture(tmp_path)
    (run/'proof-check.py').write_text('print("synthetic proof PASS")\n')
    (run/'monitor').mkdir()
    for name in ('node_monitor.py','gpu_observer.py','local_supervisor.py'):
        (run/'monitor'/name).write_text('raise SystemExit(23)\n')
    for name in ('peer_watch.py','progress_watch.py'):
        (run/name).write_text('raise SystemExit(23)\n')
    (run/'tools/flash_next_overlap_gpu_observer.py').write_text('raise SystemExit(23)\n')
    names=[p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file() and p.name!='source.sha256' and not p.name.endswith('.ok')]
    new_sha=fixture_module.manifest(run,names,run/'source.sha256')
    env['QWEN_FLASH_B759_MANIFEST_SHA256']=new_sha
    for node in (0,1):
        path=Path(env[f'QWEN_FLASH_B759_PREFLIGHT{node}'])
        row=json.loads(path.read_text());row['identity']['manifest_sha256']=new_sha
        path.write_text(json.dumps(row));env[f'QWEN_FLASH_B759_PREFLIGHT{node}_SHA256']=sha(path)
    preflight_fixture.admissions([Path(env['QWEN_FLASH_B759_PREFLIGHT0']),Path(env['QWEN_FLASH_B759_PREFLIGHT1'])],
                                 [env['QWEN_FLASH_B759_PREFLIGHT0_SHA256'],env['QWEN_FLASH_B759_PREFLIGHT1_SHA256']],run)
    parent=[sys.executable,str(run/'tools/flash_next_subreap_diagnostic.py'),
            '--output',str(tmp_path/'outer.log'),'--result',str(tmp_path/'subreaper.json'),
            '--timeout-seconds','30','--',*command]
    result=subprocess.run(parent,env=env,capture_output=True,text=True,timeout=40)
    assert result.returncode==2
    node=run/'diagnostic-node0'
    assert 'synthetic proof PASS' in (node/'native4k-ga2-proof.log').read_text()
    assert not (node/'started-utc').exists()
    assert 'monitor exited during startup' in (tmp_path/'outer.log').read_text()


def test_direct_or_wrong_recipe_cannot_launch(tmp_path):
    run,env,command=run_fixture(tmp_path)
    result=subprocess.run(command,env=env,capture_output=True,text=True,timeout=10)
    assert result.returncode==2 and 'requires the bound node-local subreaper parent' in result.stderr
    assert not (run/'diagnostic-node0/started-utc').exists()
    command[8]='configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml'
    result=subprocess.run(command,env=env,capture_output=True,text=True,timeout=10)
    assert result.returncode==2 and 'only the explicit native 4K GA2' in result.stderr


@pytest.mark.parametrize('key,value,error',[
    ('QWEN_FLASH_B759_MANIFEST_SHA256','f'*64,'bound source manifest and proof'),
    ('QWEN_FLASH_B759_PROOF_SHA256','f'*64,'bound source manifest and proof'),
    ('QWEN_FLASH_GA2_GA1_NODE0_SHA256','f'*64,'native4k GA2 data gate failed'),
    ('QWEN_FLASH_B759_PREFLIGHT1_SHA256','f'*64,'native4k GA2 preflight gate failed'),
    ('QWEN_FLASH_HEAD_RECOMPUTE','0','head-recompute 4K diagnostic requires'),
    ('FLASH_PERF_LAST','10','bound host probe window'),
    ('PYTHONOPTIMIZE','1','requires Python assertions enabled'),
    ('QWEN_FLASH_AUDIT_SESSION','different-audit-session-1234','same fresh audit/run session'),
    ('QWEN_FLASH_AUDIT_NOT_BEFORE_UTC','2099-01-01T00:00:00+00:00','native4k GA2 data gate failed'),
])
def test_changed_inputs_abort_before_gpu(tmp_path,key,value,error):
    run,env,command=run_fixture(tmp_path);env[key]=value
    parent=[sys.executable,str(run/'tools/flash_next_subreap_diagnostic.py'),
            '--output',str(tmp_path/'outer.log'),'--result',str(tmp_path/'subreaper.json'),
            '--timeout-seconds','30','--',*command]
    result=subprocess.run(parent,env=env,capture_output=True,text=True,timeout=40)
    assert result.returncode==2
    assert error in (tmp_path/'outer.log').read_text()
    assert not (run/'diagnostic-node0/started-utc').exists()
