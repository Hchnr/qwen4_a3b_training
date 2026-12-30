import json,os,signal,subprocess,sys,tempfile,time
from pathlib import Path
here=Path(__file__).parent
for i,case in enumerate(('normal','rankfail','abort','term','monitor-death')):
 out=Path(tempfile.mkdtemp(prefix='dual-guard-'+case+'-',dir='/tmp'))
 cmd=[sys.executable,str(here/'dual_guard.py'),'--script',str(here/'dual_guard_test_rank.py'),'--out',str(out),'--port',str(39761+i),'--timeout','30','--cpu-test','--case',case]
 p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 if case in ('abort','term','monitor-death'):
  end=time.monotonic()+40
  while time.monotonic()<end and p.poll() is None and not all((out/f'ready-{r}').exists() for r in (0,1)):time.sleep(.1)
  assert all((out/f'ready-{r}').exists() for r in (0,1)), (case,p.poll(),p.stdout.read() if p.poll() is not None else 'not ready',str(out))
  if case=='abort':(out/'memory.abort.json').write_text('{"reason":"simulated oom"}\n')
  elif case=='term':p.send_signal(signal.SIGTERM)
  else:
   identity=json.loads((out/'monitor-identity.json').read_text());os.kill(identity['pid'],signal.SIGKILL)
 try:stdout=p.communicate(timeout=50)[0]
 except subprocess.TimeoutExpired:p.kill();raise
 result=json.loads((out/'guard-result.json').read_text())
 assert p.returncode==(0 if case=='normal' else 1),(case,p.returncode,stdout,result)
 assert result['rescue']['tree_empty_echild'] and (result['rescue']['observer_alive_before_stop'] or case=='monitor-death'),(case,result)
 assert (not result['incidents'])==(case=='normal'),(case,result)
 print(case,'PASS',out,'rc',p.returncode,'result',json.dumps(result),flush=True)
