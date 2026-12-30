"""Isolated native-packing WORLD2 supervisor; not a production launcher.

Derived from hcr/flash-next-ga8-nvml-identity-1230@97b80e7; the cooperative
locks, PID evidence and failure cleanup remain in force.
"""
import argparse, fcntl, json, os, select, signal, subprocess, sys, time
from pathlib import Path
import outer_reaper
import verify_sources
import audit_phase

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

def process_context(pid):
 """Local /proc evidence; numeric equality with an NVML PID is not proof."""
 path=Path('/proc')/str(pid)
 try:
  record=outer_reaper.stat(pid)
  if not record:return {'pid':pid,'visible':False}
  status=(path/'status').read_text().splitlines()
  nspid=next((line.split()[1:] for line in status if line.startswith('NSpid:')),[])
  namespace=os.readlink(path/'ns/pid');after=outer_reaper.stat(pid)
  if not after or after['start']!=record['start']:return {'pid':pid,'visible':False}
  return {'pid':pid,'visible':True,'state':record['state'],'ppid':record['ppid'],
          'starttime':record['start'],'nspid':nspid,'pid_namespace':namespace}
 except (OSError,ValueError):return {'pid':pid,'visible':False}


def append_gpu_snapshot(path,event):
 """Persist evidence, including an anomalous snapshot, before any abort."""
 if path is None:return
 with Path(path).open('a',buffering=1) as stream:
  stream.write(json.dumps(event,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())


def ownership_capability():
 """No checked host-proc/namespace bridge is available in this candidate."""
 return {'verified':False,'status':'UNPROVEN',
         'reason':'NVML PID namespace mapping to local rank identities has no verified provider',
         'guard':process_context(os.getpid())}


class DeviceOwnerTracker:
 """Detect later unseen PIDs without claiming initial PID ownership."""
 def __init__(self):self.first={}
 def observe(self,owners):
  for uuid,pids in owners.items():
   if len(pids)>1:return 'target GPU concurrent compute applications'
   if pids:
    pid=next(iter(pids));previous=self.first.get(uuid)
    if previous is None:self.first[uuid]=pid
    elif previous!=pid:return 'target GPU compute PID changed with unknown ownership'
  return None


def gpu_snapshot(indices, *, require_idle, record_path=None, phase='unspecified', rank_pids=(), tracker=None):
 def query(*args):return bounded_query(['nvidia-smi',*args])
 event={'time_ns':time.time_ns(),'phase':phase,'target_indices':list(indices),
        'guard':process_context(os.getpid()),'local_ranks':[process_context(x) for x in rank_pids],
        'pid_mapping':'UNPROVEN','gpu_inventory':[],'compute_apps':[],
        'raw_gpu_rows':[],'raw_compute_app_rows':[],'error':None}
 try:
  cards={}
  event['raw_gpu_rows']=query('--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits').splitlines()
  for line in event['raw_gpu_rows']:
   fields=[x.strip() for x in line.split(',')]
   if len(fields)!=4:raise RuntimeError('malformed GPU inventory')
   index=int(fields[0])
   if index in cards:raise RuntimeError('duplicate GPU index')
   row={'index':index,'uuid':fields[1],'memory_used_mib':int(fields[2]),'utilization_percent':int(fields[3])}
   if (not row['uuid'] or row['uuid'] in {x['uuid'] for x in cards.values()}
       or row['memory_used_mib']<0 or not 0<=row['utilization_percent']<=100):
    raise RuntimeError('invalid GPU inventory values')
   cards[index]=row;event['gpu_inventory'].append(row)
  event['raw_compute_app_rows']=query('--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader,nounits').splitlines()
  for line in event['raw_compute_app_rows']:
   fields=[x.strip() for x in line.split(',')]
   if len(fields)!=3:raise RuntimeError('malformed compute app inventory')
   pid=int(fields[0])
   if pid<=0:raise RuntimeError('invalid NVML PID')
   if fields[1] not in {x['uuid'] for x in cards.values()}:raise RuntimeError('unknown compute-app GPU UUID')
   # This is visibility of a numeric PID only; it is not an ownership match.
   event['compute_apps'].append({'nvml_pid':pid,'gpu_uuid':fields[1],
                                  'memory_used_mib_raw':fields[2],
                                  'same_numeric_pid_unverified':process_context(pid)})
  if any(i not in cards for i in indices):raise RuntimeError('target GPU missing')
  selected={cards[i]['uuid'] for i in indices}
  owners={uuid:set() for uuid in selected}
  for app in event['compute_apps']:
   if app['gpu_uuid'] in owners:owners[app['gpu_uuid']].add(app['nvml_pid'])
  if require_idle and any(cards[i]['memory_used_mib']>16 or cards[i]['utilization_percent']!=0 for i in indices):
   raise RuntimeError('target GPU not idle')
  if require_idle and any(owners.values()):raise RuntimeError('target GPU has compute app')
  if not require_idle:
   error=tracker.observe(owners) if tracker is not None else (
       'target GPU concurrent compute applications' if any(len(x)>1 for x in owners.values()) else None)
   if tracker is not None:event['first_observed_pid_by_uuid']=dict(tracker.first)
   if error:raise RuntimeError(error)
 except Exception as exc:
  event['error']=f'{type(exc).__name__}: {exc}'
  append_gpu_snapshot(record_path,event)
  raise
 append_gpu_snapshot(record_path,event)
 return event

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--script',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--port',type=int,required=True)
 ap.add_argument('--manifest-sha256')
 ap.add_argument('--mode',choices=('baseline_aa','ab'),default='baseline_aa')
 ap.add_argument('--recompute',choices=('0','1'),default='0')
 ap.add_argument('--prefetch',choices=('0','default'),default='default')
 ap.add_argument('--rng-scope',choices=('0','1'),default='0')
 ap.add_argument('--aa-output',type=Path)
 ap.add_argument('--controller-pid',type=int)
 ap.add_argument('--controller-start',type=int)
 ap.add_argument('--gpus',default='0,1');ap.add_argument('--node',type=int,choices=(0,1),default=1)
 ap.add_argument('--timeout',type=int,default=240);ap.add_argument('--cpu-test',action='store_true')
 ap.add_argument('--test-controller-watch',action='store_true')
 ap.add_argument('--case',default='normal',choices=('normal','rankfail','abort','term','monitor-death'))
 a=ap.parse_args()
 if not a.script.is_absolute() or not a.script.is_file(): raise ValueError('script must be an absolute existing file')
 if (not a.out.is_absolute() or not a.out.is_relative_to('/tmp') or not a.out.is_dir()
     or a.out.resolve(strict=True)!=a.out or any(a.out.iterdir())):
  raise ValueError('fresh, nonsymlink /tmp directory required')
 if not 1024<=a.port<=65535 or not 1<=a.timeout<=1200: raise ValueError('invalid timeout/port')
 try: indices=tuple(int(x) for x in a.gpus.split(','))
 except ValueError: raise ValueError('GPU indices must be two integers')
 if indices!=(0,1): raise ValueError('this comparison is pinned to physical GPU 0 and 1')
 if not a.cpu_test and (not a.controller_pid or not a.controller_start):
  raise ValueError('a live pair controller identity is required')
 if a.test_controller_watch and (not a.cpu_test or not a.controller_pid or not a.controller_start):
  raise ValueError('controller-watch test requires CPU mode and controller identity')
 outer_reaper.begin(); incidents=[]; ranks=[]; fds=[]; locks=[]; monitor=None; identity=None; rescue=None; result=None
 old={sig:signal.signal(sig,lambda signum,frame: incidents.append(f'signal {signum}')) for sig in WATCHED}
 def mon_ok():
  if monitor.poll() is not None: return 'memory observer exited'
  if (a.out/'memory.abort.json').exists(): return 'memory observer abort'
  return None
 def controller_ok():
  if a.cpu_test and not a.test_controller_watch:return True
  state=outer_reaper.stat(a.controller_pid)
  return bool(state and state['start']==a.controller_start and state['state']!='Z')
 def send(fd,sig):
  try: signal.pidfd_send_signal(fd,sig)
  except ProcessLookupError: pass
  except OSError as e: incidents.append(f'pidfd signal {type(e).__name__}: {e}')
 try:
  if not a.cpu_test:
   if not controller_ok():raise RuntimeError('pair controller is not alive')
   bundle=Path(__file__).resolve().parent.parent
   if a.script.resolve()!=bundle/'probe.py': raise ValueError('script must be the pinned bundle probe')
   # Retain compatibility with the earlier combined lock and with the newer
   # per-device locks used by all-GPU jobs. Locks are cooperative only.
   lock=open('/tmp/qwen-flash-next-gpu01.lock','a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   for gpu in indices:
    lock=open(f'/tmp/qwen-selective-gpu{gpu}.lock','a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   source=verify_sources.verify_bundle(bundle,a.manifest_sha256)
   runtime=verify_sources.verify_runtime()
   if a.mode=='ab':
    if a.aa_output is None:raise ValueError('A/B requires an independently audited A/A output')
    audit_phase.audit(a.aa_output,mode='baseline_aa',manifest=a.manifest_sha256,
                      recompute=a.recompute,prefetch=a.prefetch,rng_scope=a.rng_scope)
   elif a.aa_output is not None:raise ValueError('A/A must not refer to a prior output')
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
   capability=ownership_capability()
   (a.out/'namespace-status.json').write_text(json.dumps(capability,indent=2)+'\n')
   gpu_snapshot(indices,require_idle=True,record_path=a.out/'gpu.jsonl',phase='preflight-1')
   time.sleep(1)
   gpu_snapshot(indices,require_idle=True,record_path=a.out/'gpu.jsonl',phase='preflight-2')
   if not controller_ok():raise RuntimeError('pair controller disappeared before rank launch')
  scrub=('PET_','TORCHELASTIC_','MASTER_','RANK','WORLD','LOCAL','GROUP','ROLE','QWEN_FLASH_','FLASH_','MKL_NUM_THREADS')
  base={k:v for k,v in os.environ.items() if not k.startswith(scrub)}
  here=Path(__file__).resolve().parent
  base.update(CUDA_VISIBLE_DEVICES='' if a.cpu_test else ','.join(map(str,indices)),WORLD_SIZE='2',LOCAL_WORLD_SIZE='2',GROUP_RANK='0',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(a.port),FLASH_TINY_RUN=str(a.out),TINY_GA='8',OMP_NUM_THREADS='1' if a.cpu_test else '2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(here.parent/'srcroot/src')+':/tmp/qwen4-kickoff-megatron',DUAL_GUARD_TEST_CASE=a.case)
  if not a.cpu_test:
   base.update(FLASH_NATIVE_PACK_TINY_EXPLICIT='1',FLASH_NATIVE_PACK_TINY_OUT=str(a.out),
               FLASH_NATIVE_PACK_TINY_EP='1',FLASH_NATIVE_PACK_TINY_MODE=a.mode,
               FLASH_NATIVE_PACK_TINY_RECOMPUTE=a.recompute,FLASH_NATIVE_PACK_TINY_PREFETCH=a.prefetch,
               FLASH_NATIVE_PACK_TINY_RNG_SCOPE=a.rng_scope)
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
  start=time.monotonic();last_size=0;last_change=start;last_gpu=0;tracker=DeviceOwnerTracker()
  while len(ranks)==2 and not incidents:
   if not controller_ok():incidents.append('pair controller lost');break
   error=mon_ok()
   if error: incidents.append(error);break
   try:
    size=(a.out/'memory.jsonl').stat().st_size
    if size>last_size:last_size=size;last_change=time.monotonic()
    if time.monotonic()-last_change>30: incidents.append('memory observer stale');break
   except OSError as e: incidents.append(f'memory observer unreadable: {e}');break
   if not a.cpu_test and time.monotonic()-last_gpu>=2:
    try:
     gpu_snapshot(indices,require_idle=False,record_path=a.out/'gpu.jsonl',phase='runtime',
                  rank_pids=[p.pid for p in ranks],tracker=tracker)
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
  result={'rank_exit_codes':codes,'incidents':incidents,'rescue':rescue,'runtime_gpu_monitor':not a.cpu_test,'gpu_locks':'cooperative','mode':a.mode,'recompute':a.recompute,'prefetch':a.prefetch,'rng_scope':a.rng_scope,'scope':'WORLD2 tiny diagnostic only; GPU polling is not a reservation'}
  (a.out/'guard-result.json').write_text(json.dumps(result,indent=2)+'\n')
  for fd in fds:os.close(fd)
  for lock in locks:lock.close()
  for sig,handler in old.items():signal.signal(sig,handler)
 return 0 if len(codes)==2 and codes==[0,0] and not incidents and rescue and rescue['tree_empty_echild'] and rescue['observer_alive_before_stop'] and not rescue['errors'] and not rescue['rescued'] else 1
if __name__=='__main__':raise SystemExit(main())
