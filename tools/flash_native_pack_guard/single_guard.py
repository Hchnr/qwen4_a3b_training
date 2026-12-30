"""Exclusive single-GPU, subreaped supervisor for the isolated TE RNG fixture.

CUDA ownership cannot be attested across the NVML PID namespace. An unexpected
target PID change or competing target process aborts; all observations persist.
The CPU-test mode never queries or reserves a GPU.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.dont_write_bytecode=True

import dual_guard
import outer_reaper
import verify_sources
import verify_te_bundle

WATCHED={signal.SIGTERM,signal.SIGINT,signal.SIGHUP}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--scope',required=True);p.add_argument('--node',type=int,choices=(0,1),required=True)
    p.add_argument('--timeout',type=int,default=300);p.add_argument('--cpu-test',action='store_true')
    p.add_argument('--case',choices=('normal','fail','term','orphan'),default='normal')
    a=p.parse_args()
    if (not a.out.is_absolute() or not a.out.is_relative_to('/tmp') or a.out.exists()
            or a.out.resolve(strict=False)!=a.out or not 1024<=a.port<=65535 or not 1<=a.timeout<=600):
        raise ValueError('fresh canonical /tmp output and valid port/timeout required')
    if not a.cpu_test and a.case!='normal':raise ValueError('fault injection requires CPU test mode')
    a.out.mkdir(mode=0o700);outer_reaper.begin()
    incidents=[];locks=[];monitor=None;child=None;fd=None;identity=None;rescue=None;code=None
    previous={sig:signal.signal(sig,lambda signum,frame:incidents.append(f'signal {signum}')) for sig in WATCHED}
    parent=outer_reaper.stat(os.getppid());parent_pid=os.getppid()
    def parent_ok():
        current=outer_reaper.stat(parent_pid)
        return bool(parent and current and current['start']==parent['start'] and current['state']!='Z')
    try:
        if not parent_ok():raise RuntimeError('guard controller identity unavailable')
        if not a.cpu_test:
            for name in ('/tmp/qwen-flash-next-gpu01.lock','/tmp/qwen-selective-gpu0.lock'):
                lock=open(name,'a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            source=verify_te_bundle.verify(a.bundle,a.manifest_sha256)
            runtime=verify_sources.verify_runtime()
            (a.out/'source-preflight.json').write_text(json.dumps({'source':source,'runtime':runtime},indent=2)+'\n')
        with (a.out/'monitor.log').open('x') as log:
            monitor=subprocess.Popen([sys.executable,str(Path(__file__).with_name('node_monitor.py')),
                '--node',str(a.node),'--output',str(a.out/'memory.jsonl'),'--stop-file',str(a.out/'memory.stop'),
                '--abort-file',str(a.out/'memory.abort.json'),'--no-checkpoint','--skip-gpu-query','--local-only',
                '--interval-seconds','1'],stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+20
        while not (a.out/'memory.jsonl').exists() and time.monotonic()<deadline and monitor.poll() is None:
            time.sleep(.1)
        stat=outer_reaper.stat(monitor.pid)
        if not stat or stat['state']=='Z' or not (a.out/'memory.jsonl').exists():raise RuntimeError('memory monitor unavailable')
        identity=a.out/'monitor-identity.json';identity.write_text(json.dumps({'pid':monitor.pid,'start':stat['start']}))
        if not a.cpu_test:
            (a.out/'namespace-status.json').write_text(json.dumps(dual_guard.ownership_capability(),indent=2)+'\n')
            dual_guard.gpu_snapshot((0,),require_idle=True,record_path=a.out/'gpu.jsonl',phase='preflight-1')
            time.sleep(1)
            dual_guard.gpu_snapshot((0,),require_idle=True,record_path=a.out/'gpu.jsonl',phase='preflight-2')
        if not parent_ok():raise RuntimeError('guard controller disappeared before launch')
        if not a.cpu_test:
            import socket
            with socket.socket() as sock:sock.bind(('127.0.0.1',a.port))
        scrub=('PET_','TORCHELASTIC_','MASTER_','RANK','WORLD','LOCAL','GROUP','ROLE','QWEN_FLASH_','FLASH_','MKL_NUM_THREADS')
        env={k:v for k,v in os.environ.items() if not k.startswith(scrub)}
        env.update(CUDA_VISIBLE_DEVICES='' if a.cpu_test else '0',OMP_NUM_THREADS='1' if a.cpu_test else '2',
            OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
            MASTER_ADDR='127.0.0.1',MASTER_PORT=str(a.port),RANK='0',LOCAL_RANK='0',WORLD_SIZE='1',
            PYTHONPATH=str(a.bundle)+':/tmp/qwen4-kickoff-megatron',FLASH_TE_RNG_REPRO_EXPLICIT='1',
            FLASH_TE_SINGLE_TEST_CASE=a.case,FLASH_TE_SINGLE_TEST_OUT=str(a.out))
        command=([sys.executable,str(Path(__file__).with_name('single_guard_test_child.py'))] if a.cpu_test else
            [dual_guard.PYTHON,str(a.bundle/'probe.py'),'--evidence',str(a.bundle/'evidence.json'),
             '--scope',a.scope,'--output',str(a.out/'te-repro.json')])
        mask=signal.pthread_sigmask(signal.SIG_BLOCK,WATCHED)
        try:
            with (a.out/'rank-0.log').open('x') as log:
                child=subprocess.Popen([sys.executable,str(Path(__file__).with_name('exec_shell.py')),*command],
                                       env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            fd=outer_reaper.pin(child.pid)
            if fd is None:raise RuntimeError('cannot pin fixture PID')
        finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
        start=time.monotonic();last_gpu=0;last_size=0;last_change=start;tracker=dual_guard.DeviceOwnerTracker()
        while not incidents:
            if not parent_ok():incidents.append('guard controller lost');break
            if monitor.poll() is not None:incidents.append('memory observer exited');break
            if (a.out/'memory.abort.json').exists():incidents.append('memory observer abort');break
            size=(a.out/'memory.jsonl').stat().st_size
            if size>last_size:last_size=size;last_change=time.monotonic()
            if time.monotonic()-last_change>30:incidents.append('memory observer stale');break
            if not a.cpu_test and time.monotonic()-last_gpu>=2:
                try:dual_guard.gpu_snapshot((0,),require_idle=False,record_path=a.out/'gpu.jsonl',
                          phase='runtime',rank_pids=[child.pid],tracker=tracker)
                except Exception as exc:incidents.append(f'GPU observer {type(exc).__name__}: {exc}');break
                last_gpu=time.monotonic()
            code=child.poll()
            if code is not None:
                if code!=0:incidents.append(f'fixture failed: {code}')
                break
            if time.monotonic()-start>a.timeout:incidents.append('timeout');break
            time.sleep(.1)
        if not a.cpu_test and code==0 and not incidents:
            post=verify_te_bundle.verify(a.bundle,a.manifest_sha256)
            if post!=source or verify_sources.verify_runtime()!=runtime:raise RuntimeError('source changed during fixture')
            result=json.loads((a.out/'te-repro.json').read_text())
            if len(result.get('calls',[]))!=2 or any(type(x.get('rng_changed')) is not bool for x in result['calls']):raise RuntimeError('invalid fixture result')
            (a.out/'source-postflight.json').write_text(json.dumps({'source':post,'runtime':runtime},indent=2)+'\n')
    except Exception as exc:incidents.append(f'{type(exc).__name__}: {exc}')
    finally:
        if child is not None and child.poll() is None:
            if fd is not None:
                try:signal.pidfd_send_signal(fd,signal.SIGTERM)
                except ProcessLookupError:pass
            else:child.terminate()
            deadline=time.monotonic()+3
            while child.poll() is None and time.monotonic()<deadline:time.sleep(.05)
            if child.poll() is None:
                if fd is not None:
                    try:signal.pidfd_send_signal(fd,signal.SIGKILL)
                    except ProcessLookupError:pass
                else:child.kill()
            try:child.wait(timeout=2)
            except subprocess.TimeoutExpired:pass
        if child is not None:code=child.poll()
        if identity is not None:
            while True:
                try:rescue=outer_reaper.drain(identity,timeout=30);break
                except Exception as exc:incidents.append(f'drain: {type(exc).__name__}: {exc}');time.sleep(.1)
        elif monitor is not None:
            monitor.terminate();monitor.wait(timeout=10)
        if fd is not None:os.close(fd)
        for lock in locks:lock.close()
        result={'fixture_exit_code':code,'incidents':incidents,'rescue':rescue,
                'runtime_gpu_monitor':not a.cpu_test,'gpu_ownership':'UNPROVEN',
                'scope':'single synthetic TE module; no model training or MFU'}
        (a.out/'guard-result.json').write_text(json.dumps(result,indent=2)+'\n')
        for sig,handler in previous.items():signal.signal(sig,handler)
    return 0 if (code==0 and not incidents and rescue and rescue['tree_empty_echild'] and not rescue['rescued'] and not rescue['errors'] and not rescue['timed_out'] and rescue['observer_alive_before_stop']) else 1


if __name__=='__main__':raise SystemExit(main())
