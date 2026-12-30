import datetime,os,signal,subprocess,sys,time
from pathlib import Path
import torch
import torch.distributed as dist
r=int(os.environ['RANK']); case=os.environ['DUAL_GUARD_TEST_CASE']; out=Path(os.environ['FLASH_TINY_RUN'])
dist.init_process_group('gloo',timeout=datetime.timedelta(seconds=30))
x=torch.tensor([r+1]);dist.all_reduce(x);assert x.item()==3
(out/f'ready-{r}').write_text('ready\n')
if case=='normal':dist.destroy_process_group();sys.exit(0)
if case=='rankfail' and r==0:sys.exit(7)
signal.signal(signal.SIGTERM,signal.SIG_IGN)
subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(300)'],start_new_session=True)
while True:time.sleep(1)
