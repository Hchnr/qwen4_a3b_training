import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT=Path(__file__).resolve().parents[2]
GUARD=ROOT/'tests/experimental/flash_next_expert_world16_guard.py'


def await_file(path,process,timeout=15):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if path.is_file():return
        if process.poll() is not None:raise AssertionError(f'guard exited early: {process.returncode}')
        time.sleep(.05)
    raise AssertionError(f'no {path}')


def launch(tmp_path,script,extra=()):
    bundle=tmp_path/'bundle';bundle.mkdir();(bundle/'layout.json').write_text('{}')
    target=tmp_path/'train.py';target.write_text(script)
    session='a'*32
    args=[sys.executable,str(GUARD),'--bundle',str(bundle),'--proof-sha256','0'*64,'--node','0',
          '--phase','baseline','--session',session,'--master-addr','127.0.0.1','--port','29501',
          '--timeout','20','--cpu-test','--test-script',str(target),*extra]
    process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    phase=bundle/'node0_baseline'
    await_file(phase/'READY',process)
    return process,phase,session


def finish(process,phase):
    try:out,err=process.communicate(timeout=25)
    finally:
        if process.poll() is None:process.kill();process.wait(timeout=5)
    assert (phase/'guard-result.json').is_file(),(out,err)
    return process.returncode,json.loads((phase/'guard-result.json').read_text())


def test_success_requires_go_and_clean_subtree(tmp_path):
    proc,phase,session=launch(tmp_path,"print('completed')\n")
    time.sleep(.2)
    assert proc.poll() is None and not (phase/'train.log').exists()
    (phase/'GO').write_text(session+'\n')
    rc,result=finish(proc,phase)
    assert rc==0 and result['success'] and result['trainer_exit_codes']==[0]
    assert result['rescue']['tree_empty_echild'] and result['rescue']['observer_alive_before_stop']


def test_nonzero_trainer_is_failure(tmp_path):
    proc,phase,session=launch(tmp_path,'raise SystemExit(13)\n')
    (phase/'GO').write_text(session+'\n')
    rc,result=finish(proc,phase)
    assert rc and not result['success'] and result['trainer_exit_codes']==[13]
    assert any('trainer exit 13' in s for s in result['incidents'])


def test_peer_abort_stops_owned_process_group(tmp_path):
    proc,phase,session=launch(tmp_path,'import time\nprint("running",flush=True)\ntime.sleep(120)\n')
    (phase/'GO').write_text(session+'\n')
    await_file(phase/'train.log',proc)
    (phase/'ABORT').write_text('coordinator\n')
    rc,result=finish(proc,phase)
    assert rc and not result['success']
    assert 'peer/coordinator abort' in result['incidents']
    assert result['rescue']['tree_empty_echild']


def test_wrong_session_does_not_start_trainer(tmp_path):
    proc,phase,session=launch(tmp_path,"print('must not run')\n")
    (phase/'GO').write_text('b'*32+'\n')
    rc,result=finish(proc,phase)
    assert rc and not result['success'] and not (phase/'train.log').exists()
    assert any('GO missing or wrong session' in s for s in result['incidents'])


def test_lost_coordinator_stops_trainer(tmp_path):
    proc,phase,session=launch(tmp_path,'import time\ntime.sleep(120)\n',
                              extra=('--test-heartbeat-seconds','1'))
    (phase/'HEARTBEAT').write_text(session+':1\n')
    (phase/'GO').write_text(session+'\n')
    rc,result=finish(proc,phase)
    assert rc and not result['success'] and 'coordinator heartbeat stale' in result['incidents']
    assert result['rescue']['tree_empty_echild']


def test_monitor_death_stops_trainer(tmp_path):
    proc,phase,session=launch(tmp_path,'import time\ntime.sleep(120)\n')
    (phase/'HEARTBEAT').write_text(session+':1\n')
    (phase/'GO').write_text(session+'\n')
    await_file(phase/'train.log',proc)
    monitor=json.loads((phase/'monitor-identity.json').read_text())
    # The guard records its own direct child before starting the trainer.
    os.kill(monitor['pid'],15)
    rc,result=finish(proc,phase)
    assert rc and not result['success'] and 'memory monitor exited' in result['incidents']


def test_gpu_query_timeout_is_bounded_in_separate_process(tmp_path):
    script=tmp_path/'query.py'
    script.write_text(
        'import sys,time\n'
        f'sys.path.insert(0,{str(GUARD.parent)!r})\n'
        'from flash_next_expert_world16_guard import bounded_query\n'
        'start=time.monotonic()\n'
        'try: bounded_query([sys.executable,"-c","import time;time.sleep(30)"],.2)\n'
        'except TimeoutError: pass\n'
        'else: raise AssertionError("missing timeout")\n'
        'assert time.monotonic()-start < 3\n')
    result=subprocess.run([sys.executable,str(script)],capture_output=True,text=True,timeout=5)
    assert result.returncode==0,result.stderr


def test_gpu_snapshot_requires_eight_idle_h100_and_rejects_extra_owner(monkeypatch):
    sys.path.insert(0,str(GUARD.parent))
    try:
        spec=importlib.util.spec_from_file_location('expert_world16_guard',GUARD)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    rows=''.join(f'{i}, GPU-{i}, NVIDIA H100, 0, 0\n' for i in range(8))
    monkeypatch.setattr(module,'bounded_query',lambda argv: rows if any('--query-gpu=' in x for x in argv) else '')
    assert len(module.gpu_snapshot(True))==8
    monkeypatch.setattr(module,'bounded_query',lambda argv: rows if any('--query-gpu=' in x for x in argv) else '10, GPU-0\n11, GPU-0\n')
    with pytest.raises(RuntimeError,match='concurrent'):
        module.gpu_snapshot(False)
    with pytest.raises(RuntimeError,match='compute process'):
        module.gpu_snapshot(True)
