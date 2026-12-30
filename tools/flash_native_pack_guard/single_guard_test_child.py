import os,signal,subprocess,sys,time
from pathlib import Path
case=os.environ['FLASH_TE_SINGLE_TEST_CASE'];out=Path(os.environ['FLASH_TE_SINGLE_TEST_OUT'])
if case=='normal':sys.exit(0)
if case=='fail':sys.exit(7)
if case=='orphan':
 p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],start_new_session=True)
 (out/'orphan.pid').write_text(str(p.pid));sys.exit(0)
if case=='term':
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 (out/'ready').write_text('ready')
 time.sleep(120)
