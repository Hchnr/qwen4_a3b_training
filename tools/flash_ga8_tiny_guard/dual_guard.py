"""Isolated GA8 WORLD2 direct-rank supervisor; not a production launcher."""
import argparse, fcntl, json, os, select, signal, subprocess, sys, time
from pathlib import Path
import outer_reaper
import verify_sources

WATCHED = {signal.SIGTERM, signal.SIGINT, signal.SIGHUP}
MONITOR = str(Path(__file__).resolve().parent / 'node_monitor.py')
PYTHON = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'

def bounded_query(command, *, timeout=5):
 """Do not wait on an uninterruptible child after a polling timeout.

 The independent memory monitor remains alive and the outer subreaper must
 drain the still-owned child before releasing locks or claiming completion.
 """
 proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
 fd=proc.stdout.fileno();os.set_blocking(fd,False);end=time.monotonic()+timeout;parts=[];size=0
 try:
  while True:
   remaining=end-time.monotonic()
   if remaining<=0:raise TimeoutError('GPU query timed out')
   ready,_,_=select.select([fd],[],[],min(.1,remaining))
   if not ready:continue
   try:block=os.read(fd,65536)
   except BlockingIOError:continue
   if not block:
    # EOF does not imply the subprocess has exited. Poll without blocking.
    while proc.poll() is None and time.monotonic()<end:time.sleep(.01)
    if proc.poll() is None:raise TimeoutError('GPU query did not exit')
    if proc.returncode:raise RuntimeError(f'GPU query failed: {proc.returncode}')
    return b''.join(parts).decode('utf-8')
   parts.append(block);size+=len(block)
   if size>1048576:raise ValueError('GPU query output exceeds limit')
 finally:
  proc.stdout.close()
  if proc.poll() is None:
   try:proc.kill()
   except ProcessLookupError:pass

def gpu_snapshot(indices, *, require_idle):
 def query(*args):return bounded_query(['nvidia-smi',*args])
 cards={}
 for line in query('--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits').splitlines():
  fields=[x.strip() for x in line.split(',')]
  if len(fields)!=4:raise RuntimeError('malformed GPU inventory')
  cards[int(fields[0])]=fields
 for i in indices:
  if i not in cards:raise RuntimeError('target GPU missing')
  if require_idle and (int(cards[i][2])>16 or int(cards[i][3])!=0):raise RuntimeError('target GPU not idle')
 owners={cards[i][1]:set() for i in indices}
 for line in query('--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits').splitlines():
  fields=[x.strip() for x in line.split(',')]
  if len(fields)!=2:raise RuntimeError('malformed compute app inventory')
  if fields[1] in owners:owners[fields[1]].add(fields[0])
 counts=[len(owners[cards[i][1]]) for i in indices]
 if require_idle and any(counts):raise RuntimeError('target GPU has compute app')
 if not require_idle and any(x>1 for x in counts):raise RuntimeError('target GPU concurrent compute applications')
 return [{'index':i,'uuid':cards[i][1],'memory_used_mib':int(cards[i][2]),
          'utilization_percent':int(cards[i][3]),'compute_app_count':counts[j]}
         for j,i in enumerate(indices)]

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--script',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--port',type=int,required=True)
 ap.add_argument('--manifest-sha256')
 ap.add_argument('--gpus',default='0,1');ap.add_argument('--node',type=int,choices=(0,1),default=1)
 ap.add_argument('--timeout',type=int,default=240);ap.add_argument('--cpu-test',action='store_true')
 ap.add_argument('--case',default='normal',choices=('normal','rankfail','abort','term','monitor-death'))
 a=ap.parse_args()
 if not a.script.is_absolute() or not a.script.is_file(): raise ValueError('script must be an absolute existing file')
 if not a.out.is_absolute() or not a.out.is_relative_to('/tmp') or not a.out.is_dir() or any(a.out.iterdir()): raise ValueError('fresh /tmp directory required')
 if not 1024<=a.port<=65535 or not 1<=a.timeout<=1200: raise ValueError('invalid timeout/port')
 try: indices=tuple(int(x) for x in a.gpus.split(','))
 except ValueError: raise ValueError('GPU indices must be two integers')
 if indices!=(0,1): raise ValueError('this comparison is pinned to physical GPU 0 and 1')
 outer_reaper.begin(); incidents=[]; ranks=[]; fds=[]; locks=[]; monitor=None; identity=None; rescue=None; result=None
 old={sig:signal.signal(sig,lambda signum,frame: incidents.append(f'signal {signum}')) for sig in WATCHED}
 def mon_ok():
  if monitor.poll() is not None: return 'memory observer exited'
  if (a.out/'memory.abort.json').exists(): return 'memory observer abort'
  return None
 def send(fd,sig):
  try: signal.pidfd_send_signal(fd,sig)
  except ProcessLookupError: pass
  except OSError as e: incidents.append(f'pidfd signal {type(e).__name__}: {e}')
 try:
  if not a.cpu_test:
   bundle=Path(__file__).resolve().parent.parent
   if a.script.resolve()!=bundle/'probe.py': raise ValueError('script must be the pinned bundle probe')
   # Retain compatibility with the earlier combined lock and with the newer
   # per-device locks used by all-GPU jobs. Locks are cooperative only.
   lock=open('/tmp/qwen-flash-next-gpu01.lock','a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   for gpu in indices:
    lock=open(f'/tmp/qwen-selective-gpu{gpu}.lock','a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   source=verify_sources.verify_bundle(bundle,a.manifest_sha256)
   runtime=verify_sources.verify_runtime()
   version_env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1',
                'PYTHONPATH':str(bundle/'srcroot/src')+':/tmp/qwen4-kickoff-megatron'}
   version_env.pop('MKL_NUM_THREADS',None)
   version_cmd='import json,sys,torch,transformers; from transformers import Qwen4ExpConfig; print(json.dumps({"python":sys.version.split()[0],"torch":torch.__version__,"cuda":torch.version.cuda,"transformers":transformers.__version__}))'
   proc=subprocess.run([PYTHON,'-c',version_cmd],env=version_env,text=True,capture_output=True,check=True,timeout=45)
   runtime['python_packages']=json.loads(proc.stdout.splitlines()[-1])
   (a.out/'source-preflight.json').write_text(json.dumps({'source':source,'runtime':runtime},indent=2)+'\n')
  with (a.out/'monitor.log').open('x') as log:
   monitor=subprocess.Popen([sys.executable,MONITOR,'--node',str(a.node),'--output',str(a.out/'memory.jsonl'),'--stop-file',str(a.out/'memory.stop'),'--abort-file',str(a.out/'memory.abort.json'),'--no-checkpoint','--skip-gpu-query','--local-only','--interval-seconds','1'],stdout=log,stderr=subprocess.STDOUT)
  deadline=time.monotonic()+20
  while not (a.out/'memory.jsonl').exists() and time.monotonic()<deadline and not incidents:
   if monitor.poll() is not None: raise RuntimeError('memory observer startup failed')
   time.sleep(.1)
  x=outer_reaper.stat(monitor.pid)
  if not x or x['state']=='Z' or not (a.out/'memory.jsonl').exists(): raise RuntimeError('memory observer identity unavailable')
  identity=a.out/'monitor-identity.json';identity.write_text(json.dumps({'pid':monitor.pid,'start':x['start']}))
  if not a.cpu_test:
   first=gpu_snapshot(indices,require_idle=True);time.sleep(1);second=gpu_snapshot(indices,require_idle=True)
   with (a.out/'gpu.jsonl').open('x') as stream:
    for sample in (first,second):stream.write(json.dumps({'time_ns':time.time_ns(),'gpus':sample})+'\n')
  scrub=('PET_','TORCHELASTIC_','MASTER_','RANK','WORLD','LOCAL','GROUP','ROLE','QWEN_FLASH_','FLASH_','MKL_NUM_THREADS')
  base={k:v for k,v in os.environ.items() if not k.startswith(scrub)}
  here=Path(__file__).resolve().parent
  base.update(CUDA_VISIBLE_DEVICES='' if a.cpu_test else ','.join(map(str,indices)),WORLD_SIZE='2',LOCAL_WORLD_SIZE='2',GROUP_RANK='0',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(a.port),FLASH_TINY_RUN=str(a.out),TINY_GA='8',OMP_NUM_THREADS='1' if a.cpu_test else '2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(here.parent/'srcroot/src')+':/tmp/qwen4-kickoff-megatron',DUAL_GUARD_TEST_CASE=a.case)
  if not incidents:
   mask=signal.pthread_sigmask(signal.SIG_BLOCK,WATCHED)
   try:
    for rank in range(2):
     env=base.copy();env.update(RANK=str(rank),LOCAL_RANK=str(rank),ROLE_RANK=str(rank))
     log=(a.out/f'rank-{rank}.log').open('x')
     try:
      child=subprocess.Popen([sys.executable,str(Path(__file__).with_name('exec_shell.py')),sys.executable if a.cpu_test else PYTHON,str(a.script)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     finally: log.close()
     ranks.append(child)
     fd=outer_reaper.pin(child.pid)
     if fd is None: raise RuntimeError('cannot pin launched rank')
     fds.append(fd)
   finally: signal.pthread_sigmask(signal.SIG_SETMASK,mask)
  start=time.monotonic();last_size=0;last_change=start;last_gpu=0
  while len(ranks)==2 and not incidents:
   error=mon_ok()
   if error: incidents.append(error);break
   try:
    size=(a.out/'memory.jsonl').stat().st_size
    if size>last_size:last_size=size;last_change=time.monotonic()
    if time.monotonic()-last_change>30: incidents.append('memory observer stale');break
   except OSError as e: incidents.append(f'memory observer unreadable: {e}');break
   if not a.cpu_test and time.monotonic()-last_gpu>=2:
    try:
     sample=gpu_snapshot(indices,require_idle=False)
     with (a.out/'gpu.jsonl').open('a') as stream:stream.write(json.dumps({'time_ns':time.time_ns(),'gpus':sample})+'\n')
    except Exception as e:incidents.append(f'GPU observer {type(e).__name__}: {e}');break
    last_gpu=time.monotonic()
   codes=[p.poll() for p in ranks]
   if any(code is not None and code!=0 for code in codes): incidents.append(f'rank failed: {codes}');break
   if all(code is not None for code in codes): break
   if time.monotonic()-start>a.timeout: incidents.append('timeout');break
   time.sleep(.1)
 except Exception as e:
  incidents.append(f'{type(e).__name__}: {e}')
 finally:
  if incidents:
   for fd in fds:send(fd,signal.SIGTERM)
   # An unpinned Popen child is still our unreaped child; terminate through Popen.
   for child in ranks[len(fds):]:
    try:child.terminate()
    except ProcessLookupError:pass
   deadline=time.monotonic()+3
   while time.monotonic()<deadline and any(p.poll() is None for p in ranks):time.sleep(.05)
   for fd in fds:send(fd,signal.SIGKILL)
  for p in ranks:
   try:p.wait(timeout=2)
   except subprocess.TimeoutExpired:incidents.append('rank failed to exit before drain')
  # drain keeps the observer alive until every rank/adopted descendant is gone.
  if identity is not None:
   while True:
    try:rescue=outer_reaper.drain(identity,timeout=30);break
    except Exception as e:
     message=f'drain {type(e).__name__}: {e}'
     if message not in incidents:incidents.append(message)
     time.sleep(.1)
  elif monitor is not None:
   # No ranks are launched until observer identity exists.
   monitor.terminate();monitor.wait(timeout=10)
  if not a.cpu_test and a.manifest_sha256:
   try:
    postflight={'source':verify_sources.verify_bundle(Path(__file__).resolve().parent.parent,a.manifest_sha256),
                'runtime':verify_sources.verify_runtime()}
    (a.out/'source-postflight.json').write_text(json.dumps(postflight,indent=2)+'\n')
   except Exception as e:incidents.append(f'source postflight {type(e).__name__}: {e}')
  codes=[p.returncode for p in ranks]
  result={'rank_exit_codes':codes,'incidents':incidents,'rescue':rescue,'runtime_gpu_monitor':not a.cpu_test,'gpu_locks':'cooperative','scope':'WORLD2 tiny diagnostic only; GPU polling is not a reservation'}
  (a.out/'guard-result.json').write_text(json.dumps(result,indent=2)+'\n')
  for fd in fds:os.close(fd)
  for lock in locks:lock.close()
  for sig,handler in old.items():signal.signal(sig,handler)
 return 0 if len(codes)==2 and codes==[0,0] and not incidents and rescue and rescue['tree_empty_echild'] and rescue['observer_alive_before_stop'] and not rescue['errors'] and not rescue['rescued'] else 1
if __name__=='__main__':raise SystemExit(main())
