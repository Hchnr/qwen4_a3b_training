"""Build a local, exclusive guarded diagnostic launch description.

Experimental artifact only: launcher/supervisor integration is not yet validated.
"""
import hashlib,json,os,re,stat,sys
from pathlib import Path
try:
 from precast_mode import expected_from_environment
except ModuleNotFoundError as exc:
 if exc.name != 'precast_mode':raise
 from tools.experimental.diagnostic_supervision.precast_mode import expected_from_environment

def build(dest,node,master,port,run,config,out,steps,checkpoint,proof):
 dest,run,config,out,checkpoint,proof=map(Path,(dest,run,config,out,checkpoint,proof))
 if not dest.is_absolute() or not dest.is_relative_to('/tmp') or dest.exists():raise ValueError('new local config required')
 if node not in ('0','1') or not 1<=int(steps)<=128 or not 1024<=int(port)<=65535:raise ValueError('invalid node/steps/port')
 if not run.is_absolute() or not run.is_relative_to('/tmp') or not out.is_absolute() or not out.is_relative_to('/tmp'):raise ValueError('local diagnostic paths required')
 if not run.is_dir() or run.resolve(strict=True)!=run or not config.is_absolute() or not config.is_file() or not config.resolve(strict=True).is_relative_to(run):raise ValueError('snapshot config required')
 if out.parent.resolve(strict=True)!=out.parent or out.exists():raise ValueError('new canonical local output required')
 if not checkpoint.is_absolute() or not checkpoint.is_dir() or not proof.is_absolute() or not proof.is_file():raise ValueError('original checkpoint and proof required')
 mode=os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT')
 if mode not in ('0','1'):raise ValueError('explicit QSA mode 0 or 1 required')
 precast=expected_from_environment(os.environ,qsa_mode=mode)
 payload={'qsa_mode':mode,'qsa_precast_mode':precast,'local_world_size':8,'module':'qwen_sft.train','torchrun_args':['--nnodes=2','--nproc-per-node=8',f'--node-rank={node}',f'--master-addr={master}',f'--master-port={port}','--max-restarts=0'],'module_args':['--config',str(config),'--out',str(out),'--native-fault-diagnostics','--init',str(checkpoint),'--import-proof',str(proof),'--memory-diagnostic','--no-checkpoint','--stop-after-step',str(steps),'--diagnostic-local-output']}
 trace_mode=os.environ.get('QWEN_FLASH_TRACE_TORCHRUN_SIGNALS','0')
 if trace_mode not in ('0','1'):raise ValueError('invalid signal tracer mode')
 required=run/'signal-trace-required.json'
 if required.exists() or required.is_symlink():
  required_stat=required.lstat()
  if not stat.S_ISREG(required_stat.st_mode) or json.loads(required.read_text())!={'schema':1,'trace_required':True}:
   raise ValueError('invalid trace-required marker')
  if trace_mode!='1':raise ValueError('this snapshot requires torchrun signal tracing')
 expected=os.environ.get('QWEN_FLASH_SIGNAL_TRACER_SHA256')
 if trace_mode=='1':
  if not isinstance(expected,str) or not re.fullmatch(r'[0-9a-f]{64}',expected):raise ValueError('pinned tracer SHA required')
  binary=run/'signal_trace_proxy';st=binary.lstat()
  if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o022 or not os.access(binary,os.X_OK):raise ValueError('unsafe tracer binary')
  if hashlib.sha256(binary.read_bytes()).hexdigest()!=expected:raise ValueError('tracer binary SHA mismatch')
  payload['signal_tracer_sha256']=expected
 elif expected is not None:
  raise ValueError('tracer SHA requires explicit trace mode')
 fd=os.open(dest,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 try:
  with os.fdopen(fd,'w') as f:json.dump(payload,f);f.write('\n');f.flush();os.fsync(f.fileno())
 except BaseException:
  dest.unlink(missing_ok=True);raise
 return payload
if __name__=='__main__':
 if len(sys.argv)!=11:raise SystemExit('expected destination node master port run config output steps checkpoint proof')
 build(*sys.argv[1:])
