import ctypes,hashlib,json,os,re,secrets,signal,socket,stat,struct,subprocess,sys,time
from pathlib import Path
from precast_mode import expected_from_environment
L=ctypes.CDLL(None,use_errno=True)
if L.prctl(36,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_CHILD_SUBREAPER')
D=Path(sys.argv[1]);test_mode=os.environ.get('GUARD_ENABLE_TEST_INJECTION')=='1'
cfg=json.loads(Path(sys.argv[2]).read_text());world=cfg['local_world_size'];mode=cfg.get('qsa_mode')
if type(world) is not int or not 1<=world<=8:raise ValueError('invalid local world size')
if mode not in ('0','1') or os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT')!=mode:raise ValueError('QSA mode mismatch before torchrun')
precast=expected_from_environment(os.environ,qsa_mode=mode)
if cfg.get('qsa_precast_mode')!=precast:raise ValueError('QSA precast mode mismatch before torchrun')
trace_mode=os.environ.get('QWEN_FLASH_TRACE_TORCHRUN_SIGNALS','0')
if trace_mode not in ('0','1'):raise ValueError('invalid signal tracer mode')
trace_enabled=trace_mode=='1'
if not trace_enabled and 'signal_tracer_sha256' in cfg:raise ValueError('tracer config requires enabled trace mode')
tracer_binary=None
if trace_enabled:
 expected=cfg.get('signal_tracer_sha256')
 if not isinstance(expected,str) or not re.fullmatch(r'[0-9a-f]{64}',expected):raise ValueError('pinned tracer SHA required')
 tracer_binary=Path(__file__).with_name('signal_trace_proxy')
 st=tracer_binary.lstat()
 if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o022 or not os.access(tracer_binary,os.X_OK):raise ValueError('unsafe tracer binary')
 parent_st=tracer_binary.parent.stat()
 if parent_st.st_uid!=os.geteuid() or parent_st.st_mode&0o022:raise ValueError('unsafe tracer parent directory')
 if hashlib.sha256(tracer_binary.read_bytes()).hexdigest()!=expected:raise ValueError('tracer binary SHA mismatch')
 if D.resolve(strict=True)!=D or not D.is_dir():raise ValueError('canonical existing output directory required')
limit=float(cfg.get('absolute_timeout_seconds',172800))
if not 0<limit<=172800:raise ValueError('invalid runtime deadline')
absolute_deadline=time.monotonic()+limit;drain_errors=[];token=secrets.token_hex(32);sock=str(D/'guard.sock')
srv=socket.socket(socket.AF_UNIX);srv.bind(sock);os.chmod(sock,0o600);srv.listen(8)
def info(pid):
 try:
  x=Path(f'/proc/{pid}/stat').read_text();f=x[x.rfind(')')+2:].split();return {'ppid':int(f[1]),'start':int(f[19]),'state':f[0]}
 except FileNotFoundError:return None
def capture(pid):
 x=info(pid)
 if x is None:return None
 try:fd=os.pidfd_open(pid)
 except ProcessLookupError:return None
 y=info(pid)
 if y is None or y['start']!=x['start']:os.close(fd);return None
 return (fd,x['start'])
def sig(fd,n):
 try:
  if test_mode and os.environ.get('GUARD_TEST_SIGNAL_FAILURE')=='1' and not (D/'release-signal-failure').exists():raise OSError('injected pidfd failure')
  signal.pidfd_send_signal(fd,n)
 except ProcessLookupError:pass
 except OSError as e:
  message=f'pidfd_send_signal: {type(e).__name__}: {e}'
  if message not in drain_errors:drain_errors.append(message)

def children():
 try:return [int(x) for x in Path(f'/proc/{os.getpid()}/task/{os.getpid()}/children').read_text().split()]
 except FileNotFoundError:return []
def write(name,obj):
 q=D/(name+'.tmp');q.write_text(json.dumps(obj));os.replace(q,D/name)
env=dict(((k,v) for k,v in os.environ.items() if not k.startswith(('PET_','TORCHELASTIC_','MASTER_','RANK','WORLD_SIZE','LOCAL_RANK','GROUP_RANK','ROLE_RANK','LOCAL_WORLD_SIZE'))),GUARD_SOCKET=sock,GUARD_TOKEN=token,CHILD_INFO=str(D/'child.json'))
class StopRequested(Exception):pass
def request_stop(signum,frame):raise StopRequested(f'signal {signum}')
signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGHUP,request_stop)
# Prevent a signal from interrupting Popen before its identity is recorded.
signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})
known={};con=[];ranks=[];failure=None;reason='simulated_memory_abort';agent=None;torchrun_pid=None;trace_socket=None;event_fd=None
try:
 env['GUARD_MODULE']=cfg['module'];env['GUARD_MODULE_ARGS']=json.dumps(cfg['module_args']);env['GUARD_EXPECTED_QSA_MODE']=mode;env['GUARD_EXPECTED_QSA_PRECAST_MODE']=precast
 launch=[sys.executable,str(Path(__file__).with_name('exec_agent.py')),*cfg['torchrun_args'],str(Path(__file__).with_name('rank_gate.py'))]
 if trace_enabled:
  env['QWEN_FLASH_SIGNAL_GUARD_PID']=str(os.getpid())
  trace_socket,child_socket=socket.socketpair()
  event_fd=os.open(D/'signal-events.jsonl',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
  try:
   agent=subprocess.Popen([str(tracer_binary),str(child_socket.fileno()),str(event_fd),'--',*launch],env=env,
       pass_fds=(child_socket.fileno(),event_fd),stdout=(D/'train.log').open('wb'),stderr=subprocess.STDOUT)
  finally:
   child_socket.close();os.close(event_fd);event_fd=None
 else:
  agent=subprocess.Popen(launch,env=env,stdout=(D/'train.log').open('wb'),stderr=subprocess.STDOUT)
 known[agent.pid]=capture(agent.pid)
 agent_info=info(agent.pid)
 if not known[agent.pid] or not agent_info or agent_info['ppid']!=os.getpid() or agent_info['start']!=known[agent.pid][1]:raise RuntimeError('agent identity unverifiable')
 # The agent identity is pinned; do not delay delivery of a pending stop signal
 # during the (bounded) tracer handshake.
 signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})
 if trace_enabled:
  trace_socket.settimeout(min(30,max(0.001,absolute_deadline-time.monotonic())))
  hello=b''
  while b'\n' not in hello and len(hello)<64:
   part=trace_socket.recv(64-len(hello))
   if not part:raise RuntimeError('tracer handshake closed')
   hello+=part
  if not re.fullmatch(rb'PID [1-9][0-9]*\n',hello):raise RuntimeError('invalid tracer handshake')
  torchrun_pid=int(hello[4:-1]);target_info=info(torchrun_pid)
  if not target_info or target_info['ppid']!=agent.pid or target_info['state'] not in ('T','t'):
   raise RuntimeError('traced torchrun parent/state unverifiable')
  known[torchrun_pid]=capture(torchrun_pid)
  again=info(torchrun_pid);proxy=info(agent.pid)
  if not known[torchrun_pid] or not again or again['ppid']!=agent.pid or again['start']!=target_info['start'] or not proxy or proxy['start']!=known[agent.pid][1]:
   raise RuntimeError('traced torchrun identity changed')
  trace_socket.sendall(b'GO\n');trace_socket.close();trace_socket=None
 else:
  torchrun_pid=agent.pid
 while len(ranks)<world:
  remaining=absolute_deadline-time.monotonic()
  if remaining<=0:raise RuntimeError('absolute runtime deadline exceeded')
  srv.settimeout(min(1,remaining))
  try:s,_=srv.accept()
  except socket.timeout:
   if agent.poll() is not None:raise RuntimeError('torchrun exited during rank registration')
   continue
  con.append(s);s.settimeout(5)
  pid,uid,_=struct.unpack('3i',s.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12));msg=json.loads(s.recv(4096));x=info(pid)
  if uid!=os.getuid() or msg.get('token')!=token or not x or x['ppid']!=torchrun_pid or type(msg.get('rank')) is not int or msg['rank'] not in range(world) or msg['rank'] in ranks or msg.get('qsa_mode') != mode or msg.get('qsa_precast_mode') != precast:raise RuntimeError('rank registration rejected')
  c=capture(pid)
  rank_info=info(pid)
  if not c or not rank_info or rank_info['ppid']!=torchrun_pid or rank_info['start']!=c[1]:
   if c:os.close(c[0])
   raise RuntimeError('rank identity unverifiable')
  known[pid]=c;ranks.append(msg['rank'])
 write('ranks-ready.json',{'registered':sorted(ranks),'qsa_mode':mode,'qsa_precast_mode':precast,'guard_pid':os.getpid()})
 # Ranks cannot execute the training module until the external supervisor
 # explicitly confirms the local observers are ready.
 deadline=min(absolute_deadline,time.monotonic()+(float(os.environ.get('GUARD_TEST_READY_TIMEOUT','30')) if test_mode else 90))
 while not (D/'supervisor.ready').is_file():
  if (D/'memory.abort.json').exists():raise RuntimeError('monitor abort before GO')
  if time.monotonic()>=deadline:raise RuntimeError('supervisor readiness timeout')
  time.sleep(.05)
 for s in con:s.sendall(b'GO\n');s.close()
 con.clear()
 write('ready.json',{'registered':sorted(ranks),'agent':torchrun_pid,**({'tracer':agent.pid} if trace_enabled else {})})
 while True:
  if time.monotonic()>=absolute_deadline:raise RuntimeError('absolute runtime deadline exceeded')
  if (D/'memory.abort.json').exists():reason='memory_or_supervisor_abort';break
  rc=agent.poll()
  if rc is not None:
   reason='torchrun_exit'
   if rc!=0:failure=f'torchrun returned {rc}'
   elif any(info(pid) and info(pid)['state']!='Z' for pid in known if pid!=agent.pid):failure='rank survived successful agent exit'
   elif trace_enabled:
    events=[json.loads(line) for line in (D/'signal-events.jsonl').read_text().splitlines()]
    if not events or events[0].get('type')!='start' or events[0].get('target_pid')!=torchrun_pid or events[-1].get('type')!='exit' or events[-1].get('target_pid')!=torchrun_pid or events[-1].get('exit_code')!=0:
     failure='signal trace incomplete or identity mismatch'
   break
  time.sleep(.05)
except Exception as e:
 failure=f'{type(e).__name__}: {e}';reason='startup_or_runtime_exception'
finally:
 # Repeated TERM/INT cannot interrupt an already active drain.
 signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGHUP,signal.SIG_IGN)
 signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})
 if trace_socket is not None:trace_socket.close()
 if event_fd is not None:os.close(event_fd)
 for s in con:
  try:s.close()
  except OSError:pass
 # All catchable paths after agent start converge here, including partial registration.
 for c in known.values():
  if c:sig(c[0],signal.SIGTERM)
 time.sleep(.5)
 deadline=time.monotonic()+(float(os.environ.get('GUARD_TEST_DRAIN_TIMEOUT','20')) if test_mode else 20);empty=False;timeout_recorded=False
 while True:
  try: adopted=children()
  except OSError as e:
   message=f'children: {type(e).__name__}: {e}'
   if message not in drain_errors:drain_errors.append(message)
   adopted=[]
  for pid in adopted:
   if pid not in known:
    try:x=capture(pid)
    except OSError as e:
     message=f'capture: {type(e).__name__}: {e}'
     if message not in drain_errors:drain_errors.append(message)
     x=None
    if x:known[pid]=x
   if known.get(pid):sig(known[pid][0],signal.SIGKILL)
  for c in list(known.values()):
   if c:sig(c[0],signal.SIGKILL)
  while True:
   try:
    p,_=os.waitpid(-1,os.WNOHANG)
    if p==0:break
   except ChildProcessError:empty=True;break
   except OSError as e:
    message=f'waitpid: {type(e).__name__}: {e}'
    if message not in drain_errors:drain_errors.append(message)
    break
  if empty:break
  if not timeout_recorded and time.monotonic()>=deadline:
   try:
    write('result.json',{'status':'INCOMPLETE','tree_empty_echild':False,'reason':'drain_timeout','errors':drain_errors})
    timeout_recorded=True
   except OSError as e:
    message=f'result_write: {type(e).__name__}: {e}'
    if message not in drain_errors:drain_errors.append(message)
  time.sleep(.05)
 status='CLEAN_EXIT_ECHILD' if empty and not failure and not drain_errors and reason=='torchrun_exit' else 'INCOMPLETE'
 write('result.json',{'status':status,'tree_empty_echild':empty,'registered_ranks':ranks,'captured_pid_count':len(known),'reason':reason,'failure':failure,'errors':drain_errors,'scope':'guarded_node_local_no_save',**({'signal_trace_scope':'torchrun_leader_thread_only','signal_trace_coverage_complete':False} if trace_enabled else {})})
 if status!='CLEAN_EXIT_ECHILD':sys.exit(1)
