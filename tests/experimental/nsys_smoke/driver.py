import json,os,pathlib,signal,subprocess,sys,time

out=pathlib.Path(sys.argv[1]); tools=out/'tools'; nsys='/usr/local/cuda/bin/nsys'
python='/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
result={'type':'single-GPU CUDA/Nsight smoke; not torchrun, training, MFU or performance measurement','results':{}}

def run_check(args):return subprocess.run(args,capture_output=True,text=True,timeout=15,check=True).stdout.strip()
def preflight():
 rows=run_check(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits']).splitlines()
 row=next([z.strip() for z in line.split(',')] for line in rows if line.split(',')[0].strip()=='0')
 apps=run_check(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'])
 if int(row[2])>4 or any(len(z.split(','))>1 and z.split(',')[1].strip()==row[1] for z in apps.splitlines()):raise RuntimeError('GPU0 no longer idle')
 current=int(pathlib.Path('/sys/fs/cgroup/memory.current').read_text());limit=int(pathlib.Path('/sys/fs/cgroup/memory.max').read_text())
 if limit-current<10*1024**3:raise RuntimeError('insufficient host memory headroom')
 return {'gpu0_uuid':row[1],'gpu0_used_mib':int(row[2]),'cgroup_headroom_bytes':limit-current,'compute_apps_before':apps}
result['preflight']=preflight()
env=os.environ.copy();env.update(RANK='0',WORLD_SIZE='1',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')

def alive(pid):
 try:
  s=pathlib.Path(f'/proc/{pid}/stat').read_text();return s[s.rfind(')')+2:].split()[0]!='Z'
 except FileNotFoundError:return False

def launch(mode):
 d=out/mode;d.mkdir();(d/'train.log').touch();session='flashgpu'+mode+out.name[-8:].replace('-','a').replace('_','b')
 cmd=['/usr/bin/python3',str(tools/'flash_next_nsys_rank_exec.py'),'--target-rank','0','--session',session,'--marker',str(d/'marker.json'),'--nsys',nsys,'--',python,str(out/'cuda_workload.py'),str(d),mode]
 f=(d/'launcher.log').open('wb');p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 return d,session,p,f

def cleanup(p,d):
 if p.poll() is None:
  try:os.killpg(p.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:p.wait(timeout=10)
  except subprocess.TimeoutExpired:
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   p.wait(timeout=5)
 # Target only if cmdline matches this unique workload and directory.
 target=d/'target.json'
 if target.exists():
  pid=json.loads(target.read_text())['pid']
  if alive(pid):
   cmd=pathlib.Path(f'/proc/{pid}/cmdline').read_bytes()
   if str(out/'cuda_workload.py').encode() in cmd and str(d).encode() in cmd:
    os.kill(pid,signal.SIGTERM)
    for _ in range(30):
     if not alive(pid):break
     time.sleep(.1)
    if alive(pid):os.kill(pid,signal.SIGKILL)

try:
 d,session,p,f=launch('capture')
 try:
  for _ in range(600):
   if (d/'marker.json').exists() and (d/'target.json').exists():break
   if p.poll() is not None:raise RuntimeError('wrapper exited before CUDA workload ready')
   time.sleep(.1)
  if not (d/'target.json').exists():raise TimeoutError('CUDA target startup timed out')
  cmd=['/usr/bin/python3',str(tools/'flash_next_nsys_capture.py'),'--target-rank','0','--session',session,'--marker',str(d/'marker.json'),'--log',str(d/'train.log'),'--output',str(d/'rank0'),'--record',str(d/'capture.jsonl'),'--nsys',nsys,'--after-step','1','--through-step','4','--wait-timeout','60','--capture-timeout','45','--cli-timeout','30']
  capture=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=100)
  p.wait(timeout=45);f.close()
  result['results']['capture']={'controller_rc':capture.returncode,'stderr':capture.stderr[-1000:],'launcher_rc':p.returncode,'target':json.loads((d/'target.json').read_text()),'record':str(d/'capture.jsonl'),'report':str(d/'rank0.nsys-rep'),'completed':(d/'completed.json').exists()}
  if capture.returncode!=0 or p.returncode!=17:raise RuntimeError('capture or target exit failed')
  export=subprocess.run([nsys,'export','--type=sqlite','--output='+str(d/'rank0.sqlite'),str(d/'rank0.nsys-rep')],capture_output=True,text=True,timeout=90)
  result['results']['capture']['export_rc']=export.returncode
  if export.returncode!=0:raise RuntimeError('Nsight SQLite export failed')
  summary=subprocess.run(['/usr/bin/python3',str(tools/'flash_next_nsys_sqlite_summary.py'),str(d/'rank0.sqlite')],capture_output=True,text=True,timeout=30)
  (d/'summary.json').write_text(summary.stdout)
  result['results']['capture']['summary_rc']=summary.returncode
  result['results']['capture']['summary_stderr']=summary.stderr[-1000:]
  if summary.returncode!=0:raise RuntimeError('Nsight GPU summary failed')
  parsed=json.loads(summary.stdout); kernels=sum(z['kernel_active_union_ns'] for z in parsed['devices']);copies=sum((z['memcpy']['union_ns'] or 0) for z in parsed['devices'])
  result['results']['capture']['kernel_union_ns']=kernels;result['results']['capture']['memcpy_union_ns']=copies
  if kernels<=0 or copies<=0:raise RuntimeError('CUDA kernel or memcpy events absent')
 finally:
  f.close();cleanup(p,d)
 d,session,p,f=launch('signal')
 try:
  for _ in range(600):
   if (d/'signal_ready').exists():break
   if p.poll() is not None:raise RuntimeError('signal wrapper exited before CUDA workload ready')
   time.sleep(.1)
  if not (d/'signal_ready').exists():raise TimeoutError('signal workload startup timed out')
  target=json.loads((d/'target.json').read_text())
  if os.getpgid(p.pid)!=p.pid:raise RuntimeError('wrapper not in own process group')
  os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=25)
  for _ in range(50):
   if not alive(target['pid']):break
   time.sleep(.1)
  result['results']['signal']={'launcher_rc':p.returncode,'target':target,'target_received_term':(d/'signal.json').exists(),'target_alive':alive(target['pid'])}
  if p.returncode!=143 or not (d/'signal.json').exists() or alive(target['pid']):raise RuntimeError('signal propagation failed')
 finally:
  f.close();cleanup(p,d)
 result['status']='PASS'
except Exception as e:
 result['status']='FAIL';result['error']=type(e).__name__+': '+str(e)
finally:
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if result['status']!='PASS':raise SystemExit(1)
