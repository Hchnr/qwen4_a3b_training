#!/usr/bin/env python3
"""Two-GPU opt-in sanity gate for post-GO Nsight + Megatron FSDP v2.

Requires a fully idle local GPU0/1 and >32 GiB cgroup headroom. Holds the
existing project GPU locks and rechecks resources before launch. This tiny,
random-input, no-checkpoint harness is not a production supervisor, WORLD16,
large-model MFU or recovery test. Never target an existing job.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
VENV = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
EXPECTED = '9b87335940465c17ffd62cbde943fc620d2ef3e8d4f1bc8bf863bc4c56be2896'


def check_gpu_idle():
    args = ['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    rows = subprocess.run(args,check=True,capture_output=True,text=True,timeout=8).stdout.splitlines()
    devices = {}
    for row in rows:
        index, uuid, memory, busy = [x.strip() for x in row.split(',')]
        devices[int(index)] = (uuid,int(memory),int(busy))
    if any(i not in devices or devices[i][1]>3 or devices[i][2]!=0 for i in (0,1)):
        raise RuntimeError('target GPU0/1 are not verified idle')
    apps = subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],
                          check=True,capture_output=True,text=True,timeout=8).stdout.splitlines()
    if any(row.split(',')[0].strip() in {devices[i][0] for i in (0,1)} for row in apps if row.strip()):
        raise RuntimeError('target GPU0/1 have a compute application')
    return True


def check_resources():
    current = int(Path('/sys/fs/cgroup/memory.current').read_text().strip())
    maximum_text = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    if maximum_text == 'max' or int(maximum_text) - current < 32*(1 << 30):
        raise RuntimeError('tiny test requires a measured cgroup headroom of at least 32 GiB')
    check_gpu_idle()
    return {'headroom_bytes': int(maximum_text)-current, 'gpu_free_mib_max':3}


def lock_gpus():
    held=[]
    try:
        for path in ('/tmp/qwen-flash-next-gpu0.lock','/tmp/qwen-flash-next-gpu01.lock'):
            f=open(path,'a+')
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            held.append(f)
        return held
    except BaseException:
        for f in held: f.close()
        raise


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        return s.getsockname()[1]


def read_completed_step(path):
    if not path.exists(): return 0
    raw=path.read_bytes()
    lines=raw[:raw.rfind(b'\n')+1].decode('utf-8',errors='replace').splitlines()
    steps=[int(m.group(1)) for line in lines if (m:=re.search(r'iteration\s+(\d+)\s*/\s*3\b',line))]
    return max(steps,default=0)


def wait_condition(predicate, guard, deadline, description, monitor):
    while time.monotonic() < deadline:
        if predicate(): return
        if not monitor.is_alive(): raise RuntimeError('tiny memory monitor stopped')
        if guard.poll() is not None: raise RuntimeError(f'guard exited before {description}')
        time.sleep(.2)
    raise TimeoutError(f'timeout waiting for {description}')


def monitor_memory(case, stop, ready):
    """Fail the tiny guard closed if its local memory budget becomes unsafe."""
    original_events = None
    try:
        with (case/'tiny-memory.jsonl').open('x') as log:
            while not stop.is_set():
                current=int(Path('/sys/fs/cgroup/memory.current').read_text())
                maximum=int(Path('/sys/fs/cgroup/memory.max').read_text())
                events=dict(x.split() for x in Path('/sys/fs/cgroup/memory.events').read_text().splitlines())
                oom,oom_kill=int(events['oom']),int(events['oom_kill'])
                if original_events is None: original_events=(oom,oom_kill)
                log.write(json.dumps({'monotonic_ns':time.monotonic_ns(),'current':current,
                                      'maximum':maximum,'oom':oom,'oom_kill':oom_kill})+'\n');log.flush()
                if maximum-current < 8*(1 << 30) or (oom,oom_kill)!=original_events:
                    raise RuntimeError('tiny memory margin or OOM condition')
                ready.set()
                stop.wait(1)
    except Exception as exc:
        tmp=case/'tiny-memory-abort.tmp'
        tmp.write_text(json.dumps({'reason':type(exc).__name__})+'\n')
        os.replace(tmp,case/'memory.abort.json')


def run_case(source, out, name, *, terminate):
    case=out/name;case.mkdir(mode=0o700)
    for name0 in ('rank_gate.py','runtime_guard.py','exec_agent.py',
                  'flash_next_nsys_post_guard.py','flash_next_nsys_rank_exec.py',
                  'flash_next_nsys_capture.py','flash_next_nsys_sqlite_summary.py'):
        shutil.copy2(source/name0,case/name0)
    shutil.copy2(ROOT/'tests/experimental/flash_next_nsys_fsdp_tiny.py',case/'flash_next_nsys_fsdp_tiny.py')
    (case/'supervisor.ready').touch()  # test handshake only, not a production memory supervisor
    (case/'results').mkdir()
    cfg={'local_world_size':2,'qsa_mode':'1','absolute_timeout_seconds':1200,
         'torchrun_args':['--nnodes=1','--nproc-per-node=2','--node-rank=0',
                          '--master-addr=127.0.0.1',f'--master-port={port()}','--max-restarts=0'],
         'module':'flash_next_nsys_fsdp_tiny','module_args':[]}
    (case/'config.json').write_text(json.dumps(cfg))
    session=f'flash_tiny_{os.getpid()}_{name}'
    e={k:v for k,v in os.environ.items() if not k.startswith(('GUARD_','PET_','TORCHELASTIC_'))}
    e.update({'QWEN_FLASH_QSA_DENSE_IMPLICIT':'1','QWEN_FLASH_NSYS':'1',
              'QWEN_FLASH_NSYS_RANK':'1','QWEN_FLASH_NSYS_SESSION':session,
              'QWEN_FLASH_NSYS_MARKER':str(case/'target.json'),
              'QWEN_FLASH_ADAMW_NVTX':'1','QWEN_FLASH_ADAMW_NVTX_RANK':'1',
              'FLASH_TINY_RUN':str(case/'results'),'FLASH_TINY_FUSED':'1',
              'CUDA_VISIBLE_DEVICES':'0,1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1',
              'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
              'PYTHONPATH':f'{case}:{source}/src:/tmp/qwen4-kickoff-megatron'})
    guard_log=(case/'guard.log').open('wb')
    monitor_stop=threading.Event()
    monitor_ready=threading.Event()
    monitor=threading.Thread(target=monitor_memory,args=(case,monitor_stop,monitor_ready),daemon=True)
    monitor.start()
    if not monitor_ready.wait(5) or not monitor.is_alive():
        monitor_stop.set();monitor.join(timeout=5);guard_log.close()
        raise RuntimeError('tiny memory monitor failed before launch')
    try:
        guard=subprocess.Popen([VENV,str(case/'runtime_guard.py'),str(case),str(case/'config.json')],
                               env=e,stdout=guard_log,stderr=subprocess.STDOUT,start_new_session=True)
    except BaseException:
        monitor_stop.set();monitor.join(timeout=5);guard_log.close()
        raise
    capture=None;capture_log=None
    try:
        wait_condition(lambda:(case/'target.json').is_file(),guard,time.monotonic()+600,'target marker',monitor)
        if terminate:
            wait_condition(lambda:read_completed_step(case/'train.log') >= 1,guard,time.monotonic()+600,
                           'first completed CUDA/FSDP update',monitor)
            guard.send_signal(signal.SIGTERM)  # owned Popen only; no broad process-group signal
        else:
            capture_log=(case/'capture.log').open('wb')
            capture=subprocess.Popen([VENV,str(case/'flash_next_nsys_capture.py'),
                '--target-rank','1','--session',session,'--marker',str(case/'target.json'),
                '--log',str(case/'train.log'),'--output',str(case/'rank1'),
                '--record',str(case/'capture.jsonl'),'--after-step','1','--through-step','3',
                '--wait-timeout','600','--capture-timeout','600'],
                env=e,stdout=capture_log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+1200
        while guard.poll() is None:
            if not monitor.is_alive(): raise RuntimeError('tiny memory monitor stopped')
            if time.monotonic()>=deadline: raise TimeoutError('tiny guard deadline exceeded')
            time.sleep(1)
        rc=guard.returncode
        capture_rc=capture.wait(timeout=120) if capture else None
        result=json.loads((case/'result.json').read_text())
        if result.get('tree_empty_echild') is not True:
            raise RuntimeError('guard did not prove descendant tree empty')
        if terminate:
            if rc==0 or result.get('status')!='INCOMPLETE':
                raise RuntimeError('terminated run did not report incomplete')
        else:
            if rc!=0 or result.get('status')!='CLEAN_EXIT_ECHILD' or capture_rc!=0:
                raise RuntimeError('normal guard or profiler failed')
            events=[json.loads(x) for x in (case/'capture.jsonl').read_text().splitlines()]
            if events[-1].get('status')!='COMPLETE' or not (case/'rank1.nsys-rep').is_file():
                raise RuntimeError('capture incomplete')
            for i in (0,1):
                r=json.loads((case/'results'/f'nsys-guarded-rank-{i}.json').read_text())
                if len(r['steps'])!=3 or not all(s['all_gradients_weights_master_m_v_step_match'] for s in r['steps']):
                    raise RuntimeError('tiny optimizer comparison failed')
        return {'case':name,'guard_rc':rc,'capture_rc':capture_rc,'guard_status':result['status'],
                'tree_empty_echild':True,'scope':'two GPU tiny; no production supervisor or WORLD16'}
    finally:
        if guard.poll() is None:
            guard.send_signal(signal.SIGTERM)
            # Keep the GPU locks held until the guard reports/reaps its own
            # descendants. It may block on a driver failure; never declare the
            # devices available merely because a cleanup timeout elapsed.
            guard.wait()
        if capture is not None and capture.poll() is None:
            # Let the controller stop its own uniquely named session in its
            # finally block; do not kill it while it might be collecting.
            capture.wait()
        monitor_stop.set()
        monitor.join(timeout=5)
        guard_log.close()
        if capture_log is not None: capture_log.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); source=a.source;out=a.output
    if (not source.is_absolute() or source.resolve(strict=True)!=source or
        hashlib.sha256((source/'source.sha256').read_bytes()).hexdigest()!=EXPECTED):
        raise ValueError('prepared profiling snapshot identity mismatch')
    if not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists() or out.parent.resolve(strict=True)!=out.parent:
        raise ValueError('new canonical /tmp output required')
    subprocess.run(['sha256sum','-c','source.sha256'],cwd=source,check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    locks=lock_gpus()
    started=False
    try:
        resources=check_resources()
        out.mkdir(mode=0o700)
        started=True
        results=[run_case(source,out,'normal',terminate=False),run_case(source,out,'term',terminate=True)]
        (out/'summary.json').write_text(json.dumps({'resources':resources,'cases':results},indent=2)+'\n')
        print(json.dumps(results))
    finally:
        if started:
            announced=False
            while True:
                try:
                    check_gpu_idle()
                    break
                except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):
                    if not announced:
                        print('GPU release unverified; retaining tiny-test locks until verified',file=sys.stderr,flush=True)
                        announced=True
                    time.sleep(5)
        for f in locks: f.close()


if __name__=='__main__':main()
