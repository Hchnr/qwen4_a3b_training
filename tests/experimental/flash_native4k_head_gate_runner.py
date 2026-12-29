"""Resource-guarded two-GPU Megatron FSDP v2 synthetic head contract."""
import fcntl,hashlib,json,os,signal,socket,subprocess,sys,time
from pathlib import Path

def reports_complete(reports, case):
 return (len(reports)==2 and {r.get('rank') for r in reports}=={0,1}
         and all(r.get('status')=='BARRIER_RETURNED' and r.get('case')==case and r.get('world')==2 for r in reports)
         and reports[0].get('global_pass') is reports[1].get('global_pass')
         and isinstance(reports[0].get('global_pass'), bool)
         and all(isinstance(r.get('local_pass'), bool) for r in reports))


def reports_valid(reports, case):
 return (reports_complete(reports, case)
         and all(r.get('global_pass') is True and r.get('local_pass') is True for r in reports))


root=Path(__file__).resolve().parents[2]; out=Path(sys.argv[1])
if not root.is_relative_to('/tmp'):raise ValueError('source must be a node-local /tmp bundle')
if not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists():raise ValueError('fresh local output required')
locks=[];p=None
try:
 for path in ('/tmp/qwen-flash-next-gpu0.lock','/tmp/qwen-flash-next-gpu1.lock','/tmp/qwen-flash-next-gpu01.lock'):
  f=open(path,'a+');fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
 current=int(Path('/sys/fs/cgroup/memory.current').read_text());maximum=int(Path('/sys/fs/cgroup/memory.max').read_text())
 if maximum-current < 32*(1<<30):raise RuntimeError('insufficient cgroup memory headroom')
 rows=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8,check=True).stdout.splitlines()
 g={int(a): (b,int(c),int(d)) for row in rows for a,b,c,d in [[x.strip() for x in row.split(',')]]}
 if any(i not in g or g[i][1]>3 or g[i][2]!=0 for i in (0,1)):raise RuntimeError('GPU0/1 not idle')
 apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],capture_output=True,text=True,timeout=8,check=True).stdout.splitlines()
 if any(row.split(',')[0].strip() in {g[i][0] for i in (0,1)} for row in apps if row.strip()):raise RuntimeError('GPU0/1 have compute apps')
 out.mkdir(mode=0o700)
 source_files = ('tests/experimental/flash_native4k_head_fsdp_contract.py',
                 'tests/experimental/flash_native4k_head_gate_runner.py',
                 'src/qwen_sft/megatron/flash_next/supervised_heads.py',
                 'src/qwen_sft/megatron/flash_next/loss_step.py')
 hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in source_files}
 (out/'source-hashes.json').write_text(json.dumps(hashes,indent=2,sort_keys=True)+'\n')
 python='/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1','GLOO_SOCKET_IFNAME':'lo','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONPATH':f'{root}/src:/tmp/qwen4-kickoff-megatron'}
 control=os.environ.get('QWEN_FLASH_HEAD_CONTROL', 'candidate')
 if control not in ('candidate','aa'):raise ValueError('invalid head contract control')
 results=[]
 for case in ('mixed','fallback_empty','boundary'):
  with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
  cmd=['taskset','-c','0-31',python,'-m','torch.distributed.run','--nnodes=1','--node-rank=0',
       '--nproc-per-node=2','--master-addr=127.0.0.1',f'--master-port={port}',
       str(root/'tests/experimental/flash_native4k_head_fsdp_contract.py'),
       '--out',str(out/case),'--sequence','4096','--slots','2048','--vocab','32768','--hidden','128','--case',case]
  if control == 'aa':cmd.append('--control-aa')
  with (out/f'{case}.log').open('wb') as log:
   p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=p.wait(timeout=600)
   except subprocess.TimeoutExpired:
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=30)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    raise
  reports = []
  for rank in (0, 1):
   path=out/case/f'rank{rank}.json'
   if path.is_file():
    with path.open() as f: reports.append(json.load(f))
  valid = reports_valid(reports, case)
  complete = reports_complete(reports, case) and all(r.get('variant') == ('dense_AA' if control == 'aa' else 'supervised_candidate') for r in reports)
  valid = valid and complete
  results.append({'case':case,'rc':rc,'both_rank_reports_pass':valid,'both_rank_reports_complete':complete})
  # A fully reported numerical failure is not a crash; continue testing the
  # fallback and boundary cases, while preserving the failing final status.
  if not complete or (rc and valid):break
 (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
 if len(results)!=3 or any(r['rc'] or not r['both_rank_reports_pass'] for r in results):raise SystemExit(1)
finally:
 if p is not None and p.poll() is None:
  os.killpg(p.pid,signal.SIGTERM);p.wait()
 for f in locks:f.close()
