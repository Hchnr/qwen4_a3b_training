#!/usr/bin/env python3
"""One-node, no-checkpoint guard for the synthetic WORLD16 EP8/EDP2 probe.

Both node guards must hold all device locks and publish READY before the
coordinator writes either GO. The guard owns only its subprocess tree. A
resource, peer-abort or rank failure prevents a successful exit. It is a test
launcher, not a production trainer or a checkpoint implementation.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import select
import signal
import shutil
import subprocess
import sys
import time

import expert_world16_outer_reaper as reaper

HERE=Path(__file__).resolve().parent
MONITOR=HERE/'expert_world16_node_monitor.py'
WATCHED=(signal.SIGTERM,signal.SIGINT,signal.SIGHUP)


def bounded_query(command, seconds=5):
    # A timed-out D-state child remains owned by our subreaper; do not wait
    # here, and do not release locks until the final descendant drain succeeds.
    proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
    fd=proc.stdout.fileno();os.set_blocking(fd,False);end=time.monotonic()+seconds;parts=[];size=0
    try:
        while True:
            remaining=end-time.monotonic()
            if remaining<=0:raise TimeoutError('GPU query timeout')
            if not select.select([fd],[],[],min(.1,remaining))[0]:continue
            try:block=os.read(fd,65536)
            except BlockingIOError:continue
            if not block:
                while proc.poll() is None and time.monotonic()<end:time.sleep(.01)
                if proc.poll() is None:raise TimeoutError('GPU query not exited')
                if proc.returncode:raise RuntimeError('GPU query failed')
                return b''.join(parts).decode()
            parts.append(block);size+=len(block)
            if size>1048576:raise ValueError('GPU query excessive output')
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            try:proc.kill()
            except ProcessLookupError:pass


def gpu_snapshot(require_idle):
    def query(*args):return bounded_query(['nvidia-smi',*args])
    cards={}
    for line in query('--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits').splitlines():
        parts=[x.strip() for x in line.split(',')]
        if len(parts)!=5:raise ValueError('malformed GPU inventory')
        cards[int(parts[0])]=parts
    if set(cards)!=set(range(8)):raise ValueError('expected exactly eight GPUs')
    if any('H100' not in v[2] for v in cards.values()):raise RuntimeError('expected H100 GPUs')
    if require_idle and any(int(v[3])>16 or int(v[4])!=0 for v in cards.values()):raise RuntimeError('GPU busy')
    owners={v[1]:set() for v in cards.values()}
    for line in query('--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits').splitlines():
        parts=[x.strip() for x in line.split(',')]
        if len(parts)!=2:raise ValueError('malformed compute app inventory')
        if parts[1] in owners:owners[parts[1]].add(parts[0])
    if require_idle and any(owners.values()):raise RuntimeError('GPU compute process present')
    if not require_idle and any(len(x)>1 for x in owners.values()):raise RuntimeError('GPU has concurrent processes')
    return [{'index':i,'uuid':cards[i][1],'name':cards[i][2],'memory_used_mib':int(cards[i][3]),
             'utilization_percent':int(cards[i][4]),'process_count':len(owners[cards[i][1]])} for i in range(8)]


def signal_group(proc,sig):
    if proc.poll() is not None:return
    # The unreaped child PID cannot be recycled; it was started in a new session.
    if os.getpgid(proc.pid)!=proc.pid:raise RuntimeError('unexpected trainer process group')
    try:os.killpg(proc.pid,sig)
    except ProcessLookupError:pass


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--proof-sha256',required=True);p.add_argument('--node',type=int,choices=(0,1),required=True)
    p.add_argument('--phase',choices=('baseline','placed'),required=True);p.add_argument('--session',required=True)
    p.add_argument('--master-addr',required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--timeout',type=int,default=900);p.add_argument('--cpu-test',action='store_true')
    p.add_argument('--test-script',type=Path);p.add_argument('--test-heartbeat-seconds',type=float)
    a=p.parse_args();bundle=a.bundle.resolve(strict=True)
    if not bundle.is_relative_to(Path('/tmp')) or not re.fullmatch('[a-f0-9]{64}',a.proof_sha256):raise ValueError('invalid bundle/proof')
    if not re.fullmatch('[a-f0-9]{32}',a.session) or not re.fullmatch('[A-Za-z0-9.:-]+',a.master_addr):raise ValueError('invalid session/address')
    if not 1024<=a.port<=65535 or not 1<=a.timeout<=1200:raise ValueError('invalid port/timeout')
    if a.cpu_test != (a.test_script is not None):raise ValueError('test script only in CPU test mode')
    if a.test_heartbeat_seconds is not None and (not a.cpu_test or a.test_heartbeat_seconds<=0):
        raise ValueError('short heartbeat deadline is CPU-test-only')
    phase_dir=bundle/f'node{a.node}_{a.phase}';phase_dir.mkdir(mode=0o700)
    reaper.begin();locks=[];monitor=None;trainer=None;identity=None;rescue=None;incidents=[];codes=[]
    old={sig:signal.signal(sig,lambda signum,frame:incidents.append(f'signal {signum}')) for sig in WATCHED}
    def mon_ok():
        if monitor.poll() is not None:return 'memory monitor exited'
        if (phase_dir/'memory.abort.json').exists():return 'memory monitor abort'
        return None
    def gpu_log(idle):
        record={'time_ns':time.time_ns(),'gpus':gpu_snapshot(idle)}
        with (phase_dir/'gpu.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    try:
        if not a.cpu_test:
            if shutil.disk_usage(bundle).free < 10*(1<<30):raise RuntimeError('less than 10 GiB local storage free')
            verify=subprocess.run([sys.executable,str(bundle/'flash_next_expert_world16_bundle.py'),'verify',
                                   '--bundle',str(bundle),'--proof-sha256',a.proof_sha256,
                                   '--megatron','/tmp/qwen4-kickoff-megatron'],capture_output=True,text=True,timeout=60)
            (phase_dir/'source-preflight.json').write_text(verify.stdout+verify.stderr)
            if verify.returncode:raise RuntimeError('source verification failed')
            for path in [*(f'/tmp/qwen-flash-next-gpu{i}{i+1}.lock' for i in range(0,8,2)),
                         *(f'/tmp/qwen-selective-gpu{i}.lock' for i in range(8))]:
                lock=open(path,'a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.phase=='placed':
                prior=json.loads((bundle/f'node{a.node}_baseline'/'guard-result.json').read_text())
                if (prior.get('success') is not True or prior.get('cpu_test') is not False
                        or prior.get('node')!=a.node or prior.get('phase')!='baseline'
                        or prior.get('proof_sha256')!=a.proof_sha256 or prior.get('trainer_exit_codes')!=[0]):
                    raise RuntimeError('local baseline not successful')
        with (phase_dir/'monitor.log').open('x') as log:
            monitor=subprocess.Popen([sys.executable,str(MONITOR),'--node',str(a.node),'--output',str(phase_dir/'memory.jsonl'),
                '--stop-file',str(phase_dir/'memory.stop'),'--abort-file',str(phase_dir/'memory.abort.json'),
                '--no-checkpoint','--skip-gpu-query','--local-only','--interval-seconds','1'],stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+20
        while not (phase_dir/'memory.jsonl').exists() and time.monotonic()<deadline and not incidents:
            if monitor.poll() is not None:raise RuntimeError('memory monitor startup failed')
            time.sleep(.1)
        state=reaper.stat(monitor.pid)
        if not state or state['state']=='Z' or not (phase_dir/'memory.jsonl').exists():raise RuntimeError('monitor identity unavailable')
        identity=phase_dir/'monitor-identity.json';identity.write_text(json.dumps({'pid':monitor.pid,'start':state['start']}))
        if not a.cpu_test:gpu_log(True);time.sleep(1);gpu_log(True)
        (phase_dir/'READY').write_text(a.session+'\n')
        deadline=time.monotonic()+120
        while not (phase_dir/'GO').exists() and time.monotonic()<deadline and not incidents:
            if (error:=mon_ok()):raise RuntimeError(error)
            if (phase_dir/'ABORT').exists():raise RuntimeError('peer/coordinator abort')
            time.sleep(.1)
        if incidents or not (phase_dir/'GO').is_file() or (phase_dir/'GO').read_text()!=a.session+'\n':raise RuntimeError('GO missing or wrong session')
        # Locks are cooperative, so repeat the GPU inventory after the peer
        # handshake and before launching a trainer.
        if not a.cpu_test:gpu_log(True)
        scrub=('PET_','TORCHELASTIC_','MASTER_','RANK','WORLD','LOCAL','GROUP','ROLE','QWEN_FLASH_','FLASH_','MKL_NUM_THREADS')
        env={k:v for k,v in os.environ.items() if not k.startswith(scrub)}
        env.update(CUDA_VISIBLE_DEVICES='' if a.cpu_test else '0,1,2,3,4,5,6,7',OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                   PYTHONPATH=str(bundle/'src')+':/tmp/qwen4-kickoff-megatron',FLASH_TINY_RUN=str(bundle/'out'),
                   FLASH_PLACEMENT_MODE=a.phase,FLASH_PLACEMENT_FILE=str(bundle/'layout.json'))
        import hashlib
        env['FLASH_PLACEMENT_SHA']=hashlib.sha256((bundle/'layout.json').read_bytes()).hexdigest()
        (bundle/'out').mkdir(exist_ok=True)
        cmd=([sys.executable,str(a.test_script)] if a.cpu_test else
             [sys.executable,'-m','torch.distributed.run','--nnodes=2','--nproc-per-node=8',f'--node-rank={a.node}',
              f'--master-addr={a.master_addr}',f'--master-port={a.port}','--max-restarts=0',
              str(bundle/'flash_next_placement_world16_probe.py')])
        with (phase_dir/'train.log').open('x') as log:
            trainer=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        trainer_fd=reaper.pin(trainer.pid)
        if trainer_fd is None:raise RuntimeError('trainer identity unavailable')
        os.close(trainer_fd)
        start=time.monotonic();last_gpu=start;size=0;last_sample=start
        last_heartbeat=start;heartbeat_value=None
        while not incidents:
            if (error:=mon_ok()):incidents.append(error);break
            if (phase_dir/'ABORT').exists():incidents.append('peer/coordinator abort');break
            heartbeat=phase_dir/'HEARTBEAT'
            if heartbeat.is_file():
                value=heartbeat.read_text()
                if not re.fullmatch(re.escape(a.session)+r':\d+\n',value):
                    incidents.append('invalid coordinator heartbeat');break
                if value!=heartbeat_value:heartbeat_value=value;last_heartbeat=time.monotonic()
            if time.monotonic()-last_heartbeat>(a.test_heartbeat_seconds or 30):
                incidents.append('coordinator heartbeat stale');break
            current=(phase_dir/'memory.jsonl').stat().st_size
            if current>size:size=current;last_sample=time.monotonic()
            if time.monotonic()-last_sample>30:incidents.append('memory monitor stale');break
            if not a.cpu_test and time.monotonic()-last_gpu>=5:
                try:gpu_log(False)
                except Exception as e:incidents.append(f'GPU monitor {type(e).__name__}: {e}');break
                last_gpu=time.monotonic()
            code=trainer.poll()
            if code is not None:
                codes.append(code)
                if code:incidents.append(f'trainer exit {code}')
                break
            if time.monotonic()-start>a.timeout:incidents.append('trainer timeout');break
            time.sleep(.1)
    except Exception as e:incidents.append(f'{type(e).__name__}: {e}')
    finally:
        if trainer is not None and trainer.poll() is None:
            try:signal_group(trainer,signal.SIGTERM)
            except Exception as e:incidents.append(f'TERM error {e}')
            deadline=time.monotonic()+5
            while trainer.poll() is None and time.monotonic()<deadline:time.sleep(.05)
            if trainer.poll() is None:
                try:signal_group(trainer,signal.SIGKILL)
                except Exception as e:incidents.append(f'KILL error {e}')
        if trainer is not None:
            try:trainer.wait(timeout=2)
            except subprocess.TimeoutExpired:incidents.append('trainer failed to exit before drain')
            if not codes:codes.append(trainer.returncode)
        if identity is not None:
            while True:
                try:rescue=reaper.drain(identity,timeout=30);break
                except Exception as e:
                    msg=f'drain {type(e).__name__}: {e}'
                    if msg not in incidents:incidents.append(msg)
                    time.sleep(.1)
        elif monitor is not None:
            monitor.terminate();monitor.wait(timeout=10)
        if not a.cpu_test:
            try:
                verify=subprocess.run([sys.executable,str(bundle/'flash_next_expert_world16_bundle.py'),'verify',
                                       '--bundle',str(bundle),'--proof-sha256',a.proof_sha256,
                                       '--megatron','/tmp/qwen4-kickoff-megatron'],capture_output=True,text=True,timeout=60)
                (phase_dir/'source-postflight.json').write_text(verify.stdout+verify.stderr)
                if verify.returncode:incidents.append('source postflight failed')
            except Exception as e:incidents.append(f'source postflight {type(e).__name__}: {e}')
        success=(codes==[0] and not incidents and rescue is not None and rescue['tree_empty_echild']
                 and rescue['observer_alive_before_stop'] and not rescue['errors'] and not rescue['rescued'])
        result={'success':bool(success),'trainer_exit_codes':codes,'incidents':incidents,'rescue':rescue,
                'node':a.node,'phase':a.phase,'session':a.session,'proof_sha256':a.proof_sha256,
                'cpu_test':a.cpu_test,
                'scope':'synthetic WORLD16 no checkpoint; GPU locks are cooperative'}
        (phase_dir/'guard-result.json').write_text(json.dumps(result,indent=2)+'\n')
        for lock in locks:lock.close()
        for sig,handler in old.items():signal.signal(sig,handler)
    return 0 if success else 1


if __name__=='__main__':raise SystemExit(main())
