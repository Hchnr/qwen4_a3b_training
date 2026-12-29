"""Diagnostic peer identity checks; all processes in these tests are test-owned."""
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPT=Path(__file__).resolve().parents[2]/'tools/flash_next_train_node.sh'
text=SCRIPT.read_text(); helpers=text.split('# BEGIN PROCESS IDENTITY HELPERS\n',1)[1].split('# END PROCESS IDENTITY HELPERS',1)[0]


def start_tick(pid):
    raw=Path(f'/proc/{pid}/stat').read_text()
    return int(raw[raw.rfind(')')+2:].split()[19])


def alive(pid,start):
    run=subprocess.run(['bash','-c',helpers+'\nproc_identity_alive "$1" "$2"','_',str(pid),str(start)],
                       capture_output=True,text=True,timeout=5)
    return run.returncode==0


def test_live_reuse_and_exited_peer_identity():
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'])
    try:
        tick=start_tick(child.pid)
        assert alive(child.pid,tick)
        assert not alive(child.pid,tick+1)
        child.terminate();child.wait(timeout=5)
        assert not alive(child.pid,tick)
    finally:
        if child.poll() is None:child.kill();child.wait(timeout=5)


def test_zombie_peer_is_not_healthy_even_if_kill_zero_succeeds():
    script='''import os,time
pid=os.fork()
if pid==0: os._exit(0)
print(pid,flush=True)
time.sleep(20)
'''
    parent=subprocess.Popen([sys.executable,'-c',script],stdout=subprocess.PIPE,text=True)
    try:
        pid=int(parent.stdout.readline())
        for _ in range(100):
            raw=Path(f'/proc/{pid}/stat').read_text(); f=raw[raw.rfind(')')+2:].split()
            if f[0]=='Z':break
            time.sleep(.01)
        assert f[0]=='Z';tick=int(f[19]);os.kill(pid,0)
        assert not alive(pid,tick)
    finally:
        parent.terminate();parent.wait(timeout=5)


def test_process_name_with_spaces_does_not_confuse_starttime():
    script='''import ctypes,time
libc=ctypes.CDLL(None);libc.prctl(15,b"peer test",0,0,0)
print("READY",flush=True)
time.sleep(20)
'''
    child=subprocess.Popen([sys.executable,'-c',script],stdout=subprocess.PIPE,text=True)
    try:
        assert child.stdout.readline().strip()=='READY'
        assert alive(child.pid,start_tick(child.pid))
    finally:
        child.terminate();child.wait(timeout=5)


def test_diagnostic_loop_uses_bound_peer_identity_before_supervisor_wait():
    diagnostic=text.split('while kill -0 "$job_pid"',1)[1].split('        continue\n',1)[0]
    assert 'proc_identity_alive "$peer_watch_pid" "$peer_watch_start"' in diagnostic
    assert diagnostic.index('proc_identity_alive "$peer_watch_pid"') < diagnostic.index('read -r -t 3')
    assert "TCP peer watchdog exited" in diagnostic
    assert 'kill -TERM "$job_pid"' in diagnostic


def test_pair_harness_uses_exact_launcher_identity_helpers():
    harness=(Path(__file__).resolve().parents[1]/'experimental'/'progress_async_evidence'/'peer_pair'/'harness.sh').read_text()
    assert helpers in harness
