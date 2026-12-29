import json,os,pathlib,signal,sys,time
import torch

out=pathlib.Path(sys.argv[1]); mode=sys.argv[2]
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
assert torch.cuda.device_count()==1
with torch.cuda.device(0):
 x=torch.empty((1024,1024),device='cuda',dtype=torch.float32)
 h=torch.ones((1024,1024),dtype=torch.float32,pin_memory=True)
 dest=torch.empty_like(h,pin_memory=True)
 ready={'pid':os.getpid(),'ppid':os.getppid(),'pgid':os.getpgrp(),'device':torch.cuda.get_device_name(0)}
 (out/'target.json').write_text(json.dumps(ready))
 def stop(sig,frame):
  (out/'signal.json').write_text(json.dumps({'signal':sig,'pid':os.getpid()}))
  raise SystemExit(143)
 signal.signal(signal.SIGTERM,stop)
 if mode=='signal':
  x.copy_(h,non_blocking=True);torch.cuda.synchronize()
  (out/'signal_ready').write_text('ready')
  time.sleep(60)
  raise SystemExit(2)
 for i in range(1,7):
  with torch.cuda.nvtx.range(f'flash.smoke.step.{i}'):
   x.copy_(h,non_blocking=True)
   y=torch.relu(x @ x)
   dest.copy_(y,non_blocking=True)
   torch.cuda.synchronize()
  assert float(dest[0,0])==1024.
  with (out/'train.log').open('a') as f:
   f.write(f'iteration {i}/6 | done\n');f.flush()
  time.sleep(3)
(out/'completed.json').write_text(json.dumps({'steps':6,'finite':True}))
raise SystemExit(17)
