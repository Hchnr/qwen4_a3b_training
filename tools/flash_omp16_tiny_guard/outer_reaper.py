"""Experimental exclusive subreaper for one diagnostic launcher tree."""
import ctypes,json,os,signal,time
from pathlib import Path

def begin():
 lib=ctypes.CDLL(None,use_errno=True)
 if lib.prctl(36,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_CHILD_SUBREAPER')

def stat(pid):
 try:
  x=Path(f'/proc/{pid}/stat').read_text();f=x[x.rfind(')')+2:].split();return {'ppid':int(f[1]),'start':int(f[19]),'state':f[0]}
 except FileNotFoundError:return None

def kids():
 return [int(x) for x in Path(f'/proc/{os.getpid()}/task/{os.getpid()}/children').read_text().split()]

def pin(pid,start=None):
 a=stat(pid)
 if not a or a['ppid']!=os.getpid() or start is not None and a['start']!=start:return None
 try:fd=os.pidfd_open(pid)
 except ProcessLookupError:return None
 b=stat(pid)
 if not b or b['ppid']!=os.getpid() or b['start']!=a['start']:os.close(fd);return None
 return fd

def drain(monitor_path,*,timeout=30,_test_signal=False):
 """Never signal an unidentified monitor; retain it until adopted siblings end."""
 monitor=None;errors=[];rescued=[];timed_out=False;observer_alive_on_adoption=None;observer_alive_before_stop=None;end=time.monotonic()+timeout
 p=Path(monitor_path)
 while True:
  if monitor is None and p.is_file():
   try:
    x=json.loads(p.read_text());monitor=(int(x['pid']),int(x['start']))
   except (ValueError,KeyError,TypeError,OSError) as e:
    message='invalid monitor identity: '+str(e)
    if message not in errors:errors.append(message)
  try:current=kids()
  except OSError as e:
   if str(e) not in errors:errors.append(str(e))
   current=None
  if current is not None and not current:
   try:
    pid,_=os.waitpid(-1,os.WNOHANG)
    if pid:continue
   except ChildProcessError:break
   # A live child can exist across procfs enumeration; never report empty.
   time.sleep(.05)
   continue
  if current is not None and monitor is None:
   for pid in current:
    try:
     x=stat(pid)
     if x and x['state']=='Z':
      try:os.waitpid(pid,os.WNOHANG)
      except ChildProcessError:pass
    except OSError as e:
     message=str(e)
     if message not in errors:errors.append(message)
  if _test_signal:
   _test_signal=False
   os.kill(os.getpid(),signal.SIGHUP)
  if current is not None and monitor is not None:
   if observer_alive_on_adoption is None:
    x=stat(monitor[0]);observer_alive_on_adoption=bool(x and x['start']==monitor[1] and x['state']!='Z')
   for pid in current:
    if pid==monitor[0] and (x:=stat(pid)) and x['start']==monitor[1]:continue
    try:
     identity=stat(pid)
     if identity and identity['state']=='Z':
      try:os.waitpid(pid,os.WNOHANG)
      except ChildProcessError:pass
      continue
     fd=pin(pid)
     if fd is not None:
      try:
       name=Path(f'/proc/{pid}/comm').read_text().strip()
       signal.pidfd_send_signal(fd,signal.SIGKILL)
       rescued.append({'pid':pid,'name':name,'state':identity['state'] if identity else 'unknown'})
      except ProcessLookupError:pass
      finally:os.close(fd)
     try:os.waitpid(pid,os.WNOHANG)
     except ChildProcessError:pass
    except OSError as e:
     if str(e) not in errors:errors.append(str(e))
   try:current=kids()
   except OSError:current=None
   if current==[monitor[0]]:
    if observer_alive_before_stop is None:
     x=stat(monitor[0]);observer_alive_before_stop=bool(x and x['start']==monitor[1] and x['state']!='Z')
    fd=pin(*monitor)
    if fd is not None:
     try:signal.pidfd_send_signal(fd,signal.SIGTERM)
     except ProcessLookupError:pass
     finally:os.close(fd)
    try:os.waitpid(monitor[0],os.WNOHANG)
    except ChildProcessError:pass
  if time.monotonic()>=end:timed_out=True
  # Timeout is not proof of cleanup. Keep the memory observer and keep trying.
  time.sleep(.05)
 return {'tree_empty':True,'tree_empty_echild':True,'rescued':rescued,'errors':errors,'timed_out':timed_out,'monitor_identity_recorded':monitor is not None,'observer_alive_on_adoption':observer_alive_on_adoption,'observer_alive_before_stop':observer_alive_before_stop}

def run_guarded(command,env,monitor_path,exec_shell):
 """Own a shell subtree, retaining signal handlers until all children exit."""
 import subprocess,sys
 begin()
 watched={signal.SIGTERM,signal.SIGINT,signal.SIGHUP}
 old_mask=signal.pthread_sigmask(signal.SIG_BLOCK,watched)
 process=None;child_fd=None;handler_errors=[];signals_seen=[];run_error=None;rc=1;rescue=None
 def stop(_signum,_frame):
  signals_seen.append(_signum)
  if child_fd is not None:
   try:signal.pidfd_send_signal(child_fd,signal.SIGTERM)
   except ProcessLookupError:pass
   except OSError as e:handler_errors.append(f'{type(e).__name__}: {e}')
 old={sig:signal.signal(sig,stop) for sig in watched}
 try:
  try:
   process=subprocess.Popen([sys.executable,str(exec_shell),*command],env=env)
   child_fd=pin(process.pid)
   if child_fd is None:raise RuntimeError('launcher child identity unavailable')
   if env.get('OUTER_TEST_ENABLE')=='1' and env.get('OUTER_TEST_START_SIGNAL')=='1':os.kill(os.getpid(),signal.SIGTERM)
   signal.pthread_sigmask(signal.SIG_SETMASK,old_mask)
   rc=process.wait()
  except Exception as e:
   run_error=f'{type(e).__name__}: {e}'
   # An unreaped Popen child still owns its PID; signal only that child.
   if process is not None:
    try:process.terminate()
    except ProcessLookupError:pass
    except OSError as x:handler_errors.append(f'terminate: {type(x).__name__}: {x}')
   signal.pthread_sigmask(signal.SIG_SETMASK,old_mask)
  # Never leave descendants unguarded on a recoverable drain error.
  while True:
   try:
    rescue=drain(monitor_path,_test_signal=env.get('OUTER_TEST_ENABLE')=='1' and env.get('OUTER_TEST_DRAIN_SIGNAL')=='1')
    break
   except Exception as e:
    message=f'drain: {type(e).__name__}: {e}'
    if message not in handler_errors:handler_errors.append(message)
    time.sleep(.05)
  if run_error or handler_errors or signals_seen:rc=1
  if run_error:rescue['run_error']=run_error
  if handler_errors:rescue['handler_errors']=handler_errors
  if signals_seen:rescue['signals_seen']=signals_seen
  return rc,rescue
 finally:
  signal.pthread_sigmask(signal.SIG_BLOCK,watched)
  for sig,handler in old.items():signal.signal(sig,handler)
  if child_fd is not None:os.close(child_fd)
  signal.pthread_sigmask(signal.SIG_SETMASK,old_mask)
