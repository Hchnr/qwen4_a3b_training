import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tempfile
import pytest

PATH=Path(__file__).with_name('gpu_observer.py')
spec=importlib.util.spec_from_file_location('gpu_observer_async',PATH)
gpu=importlib.util.module_from_spec(spec);spec.loader.exec_module(gpu)


def proc_state(pid):
    try:
        raw=Path(f'/proc/{pid}/stat').read_text(); return raw[raw.rfind(')')+2:].split()[0]
    except FileNotFoundError:return None


def test_health_never_treats_missing_as_valid_and_requires_all_eight():
    h=gpu.GPUHealth(1)
    valid=[{'index':i,'uuid':f'GPU-{i}','memory_used_mib':0,'memory_total_mib':81559,'utilization_percent':0} for i in range(8)]
    assert not h.check(valid,0)
    assert not h.check({'error':'pending'},1)
    assert h.check({'error':'pending'},1_000_000_001)
    assert not h.check(valid,1_100_000_000)
    assert not h.check(valid[:-1],1_200_000_000)
    assert h.check(valid[:-1],2_200_000_000)


def test_uninterruptible_child_does_not_block_timeout_or_close(monkeypatch):
    class NeverReaped:
        pid=1234
        def poll(self):return None
        def wait(self,*a,**kw):raise AssertionError('must never synchronously wait')
    class Output:
        def close(self):pass
    q=gpu.GPUQuery(query_timeout=1);q.proc=NeverReaped();q.pidfd=os.open('/dev/null',os.O_RDONLY);q.output=Output();q.started=0
    sent=[];monkeypatch.setattr(gpu.signal,'pidfd_send_signal',lambda fd,sig:sent.append(sig))
    assert q.sample(1_000_000_000)=={'error':'GPU query timed out; child not yet reaped'}
    assert q.sample(2_000_000_000)=={'error':'GPU query timed out; child not yet reaped'}
    start=time.monotonic();q.close();assert time.monotonic()-start < .2
    assert sent == [signal.SIGKILL]


def fake_env(tmp_path,script):
    bindir=tmp_path/'bin';bindir.mkdir();exe=bindir/'nvidia-smi';exe.write_text('#!/bin/sh\n'+script);exe.chmod(0o755)
    return dict(os.environ,PATH=str(bindir)+os.pathsep+os.environ['PATH'])


def test_real_stuck_query_produces_bounded_failure_and_no_replacement(tmp_path):
    marker=tmp_path/'pids';env=fake_env(tmp_path,f'echo $$ >> "{marker}"\nexec sleep 30\n')
    out=tmp_path/'gpu.jsonl';stop=tmp_path/'stop';begin=time.monotonic()
    p=subprocess.run([sys.executable,str(PATH),'--output',str(out),'--stop-file',str(stop),
                      '--interval-seconds','.05','--error-grace-seconds','.3','--query-timeout-seconds','.1'],
                     env=env,text=True,capture_output=True,timeout=4)
    assert p.returncode==1 and time.monotonic()-begin<3,p.stderr
    rows=[json.loads(x) for x in out.read_text().splitlines()]
    assert rows[-1]['status']=='failed' and all(not isinstance(x['gpus'],list) for x in rows)
    assert any(isinstance(x['query']['pid'],int) for x in rows)
    assert any(x['query']['cancelled'] for x in rows)
    # Query may be replaced after the killed child has actually exited; no
    # query can be duplicated while a previous child remains unreaped.
    for pid in map(int,marker.read_text().splitlines()):
        for _ in range(50):
            state=proc_state(pid)
            if state in (None,'Z'):break
            time.sleep(.02)
        assert state in (None,'Z')


def test_valid_samples_reset_grace_and_orderly_stop(tmp_path):
    env=fake_env(tmp_path,'for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-$i, 0, 81559, 0"; done\n')
    out=tmp_path/'gpu.jsonl';stop=tmp_path/'stop'
    p=subprocess.Popen([sys.executable,str(PATH),'--output',str(out),'--stop-file',str(stop),
                        '--interval-seconds','.05','--error-grace-seconds','2','--query-timeout-seconds','1'],env=env)
    try:
        rows=[]
        for _ in range(100):
            if out.exists(): rows=[json.loads(x) for x in out.read_text().splitlines()]
            if sum(isinstance(x['gpus'],list) for x in rows)>=2:break
            time.sleep(.02)
        assert sum(isinstance(x['gpus'],list) for x in rows)>=2
        stop.touch();assert p.wait(timeout=5)==0
    finally:
        if p.poll() is None:p.kill();p.wait(timeout=5)


@pytest.fixture
def local_tmp():
    with tempfile.TemporaryDirectory(prefix='gpu-observer-test-', dir='/tmp') as path:
        yield Path(path)


def test_gpu_failure_still_terminates_test_owned_job_via_real_supervisor(local_tmp):
    tmp_path=local_tmp
    env=fake_env(tmp_path,'exec sleep 30\n');fixture=Path(__file__).with_name('local_supervisor_fixture.py')
    def sleeper():return subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
    def writer(path):return subprocess.Popen([sys.executable,'-c',
        'import sys,time\nf=open(sys.argv[1],"a",buffering=1)\nwhile True:\n f.write("tick\\n");time.sleep(.05)\n',str(path)])
    children=[]
    try:
        launcher,target=sleeper(),sleeper();children.extend([launcher,target]);mp,pp,gp=tmp_path/'memory',tmp_path/'progress',tmp_path/'gpu'
        mem,progress=writer(mp),writer(pp);children.extend([mem,progress])
        observer=subprocess.Popen([sys.executable,str(PATH),'--output',str(gp),'--stop-file',str(tmp_path/'gpu-stop'),
                 '--interval-seconds','.05','--error-grace-seconds','.7','--query-timeout-seconds','.15'],env=env);children.append(observer)
        for _ in range(100):
            if all(p.exists() and p.stat().st_size for p in (mp,pp,gp)):break
            time.sleep(.01)
        assert all(p.exists() and p.stat().st_size for p in (mp,pp,gp))
        def ident(name,p):
            raw=Path(f'/proc/{p.pid}/stat').read_text();start=raw[raw.rfind(')')+2:].split()[19];return f'{name}:{p.pid}:{start}'
        log=tmp_path/'guard.jsonl'
        guard=subprocess.Popen([sys.executable,str(fixture),'--watch',ident('memory',mem)+':'+str(mp),
          '--watch',ident('progress',progress)+':'+str(pp),'--watch',ident('gpu',observer)+':'+str(gp),
          '--target',ident('launcher',launcher),'--target',ident('torchrun',target),
          '--abort-file',str(tmp_path/'abort'),'--stop-file',str(tmp_path/'stop'),'--log',str(log),
          '--stale-seconds','2','--interval-seconds','.05'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        children.append(guard)
        assert guard.wait(timeout=5)==1
        record=json.loads(log.read_text().splitlines()[-1]);assert record['reason']=='gpu exited or identity changed'
        assert launcher.wait(timeout=5)==-signal.SIGTERM and target.wait(timeout=5)==-signal.SIGTERM
    finally:
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)


def test_pidfd_setup_failure_never_spawns_repeated_helpers(monkeypatch):
    monkeypatch.setattr(gpu.os,'pidfd_open',lambda *_args: (_ for _ in ()).throw(PermissionError('denied')))
    q=gpu.GPUQuery(command=[sys.executable,'-c','import time;time.sleep(30)'])
    try:
        first=q.sample(time.monotonic_ns());pid=q.proc.pid
        assert 'PermissionError' in first['error']
        for _ in range(5):
            assert q.sample(time.monotonic_ns())==first and q.proc.pid==pid
    finally:q.close()


def test_late_success_after_cancellation_is_not_a_valid_sample():
    class Finished:
        def poll(self):return 0
    q=gpu.GPUQuery();q.proc=Finished();q.pidfd=os.open('/dev/null',os.O_RDONLY)
    q.output=tempfile.TemporaryFile(mode='w+t');q.output.write('0, GPU-0, 0, 81559, 0\n');q.output.flush();q.started=0;q.cancelled=True
    assert q.sample(1_000_000_000)=={'error':'GPU query result timed out'}
    assert q.proc is None


def test_sigterm_of_observer_does_not_wait_for_query(tmp_path):
    marker=tmp_path/'pid';env=fake_env(tmp_path,f'echo $$ > "{marker}"\nexec sleep 30\n')
    out=tmp_path/'gpu.jsonl';stop=tmp_path/'stop'
    p=subprocess.Popen([sys.executable,str(PATH),'--output',str(out),'--stop-file',str(stop),
                        '--interval-seconds','.05','--error-grace-seconds','20','--query-timeout-seconds','10'],env=env)
    try:
        for _ in range(100):
            if marker.exists():break
            time.sleep(.02)
        assert marker.exists();child=int(marker.read_text());begin=time.monotonic();p.terminate()
        assert p.wait(timeout=3)==143 and time.monotonic()-begin<2
        for _ in range(50):
            state=proc_state(child)
            if state in (None,'Z'):break
            time.sleep(.02)
        assert state in (None,'Z')
    finally:
        if p.poll() is None:p.kill();p.wait(timeout=5)


def test_valid_then_stalled_query_eventually_fails_closed(tmp_path):
    marker=tmp_path/'query-count'
    script=f'''if [ ! -e "{marker}" ]; then
  echo first > "{marker}"
  for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-$i, 0, 81559, 0"; done
else
  exec sleep 30
fi
'''
    env=fake_env(tmp_path,script);out=tmp_path/'gpu.jsonl';stop=tmp_path/'stop'
    p=subprocess.run([sys.executable,str(PATH),'--output',str(out),'--stop-file',str(stop),
                      '--interval-seconds','.05','--error-grace-seconds','1.2','--query-timeout-seconds','.5'],
                     env=env,text=True,capture_output=True,timeout=8)
    assert p.returncode==1,p.stderr
    rows=[json.loads(x) for x in out.read_text().splitlines()]
    assert any(isinstance(x['gpus'],list) for x in rows)
    assert rows[-1]['status']=='failed' and not isinstance(rows[-1]['gpus'],list)


def test_nonfinite_timeout_or_grace_is_rejected(tmp_path):
    for option in ('--interval-seconds','--error-grace-seconds','--query-timeout-seconds'):
        p=subprocess.run([sys.executable,str(PATH),'--output',str(tmp_path/'unused'),'--stop-file',str(tmp_path/'stop'),
                          option,'nan'],text=True,capture_output=True,timeout=3)
        assert p.returncode==2 and 'invalid interval, grace, or query timeout' in p.stderr
