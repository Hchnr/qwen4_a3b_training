"""Subreaper for one traced runtime guard; keep inherited device locks until ECHILD."""
import ctypes, json, os, signal, subprocess, sys, time
from pathlib import Path

parent_pid = int(os.environ.pop('QWEN_FLASH_EXPECTED_LAUNCHER_PID', '0'))
if parent_pid <= 1 or os.getppid() != parent_pid:
    raise SystemExit('missing or mismatched launcher parent')
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(36, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER')
out = Path(sys.argv[1])
config = sys.argv[2]
base = Path(__file__).resolve().parent
signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
oldmask = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
child = None
seen = []
errors = []
rescued = []

def stop(signum, _frame):
    seen.append(signum)
    if child is not None and child.poll() is None:
        try:
            child.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass

for sig in signals:
    signal.signal(sig, stop)
if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG')
if os.getppid() != parent_pid:
    raise SystemExit('launcher parent disappeared')
try:
    env = dict(os.environ, QWEN_FLASH_OUTER_PID=str(os.getpid()))
    child = subprocess.Popen([sys.executable, str(base/'exec_guard.py'), str(base/'runtime_guard.py'), str(out), config], env=env)
    signal.pthread_sigmask(signal.SIG_SETMASK, oldmask)
    rc = child.wait()
finally:
    signal.pthread_sigmask(signal.SIG_SETMASK, oldmask)

# Only directly adopted children are touched. A pidfd pins identity; keep waiting
# even after timeout (including D state) so locks cannot be released early.
deadlines = {}
timed_out = False
start = time.monotonic()
while True:
    try:
        while True:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if not pid:
                break
    except ChildProcessError:
        break
    try:
        children = [int(p) for p in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]
        for pid in children:
            try:
                fd = os.pidfd_open(pid)
                try:
                    st = Path(f'/proc/{pid}/stat').read_text(); fields = st[st.rfind(')')+2:].split()
                    if int(fields[1]) != os.getpid():
                        continue
                    now = time.monotonic()
                    first = deadlines.setdefault((pid, int(fields[19])), now)
                    sig = signal.SIGTERM if now-first < 5 else signal.SIGKILL
                    signal.pidfd_send_signal(fd, sig)
                    if pid not in [x['pid'] for x in rescued]:
                        rescued.append({'pid': pid, 'start': int(fields[19]), 'first_signal': int(sig)})
                finally:
                    os.close(fd)
            except (ProcessLookupError, FileNotFoundError):
                pass
    except OSError as e:
        errors.append(str(e))
    if time.monotonic() - start > 30:
        timed_out = True
    time.sleep(.05)
result = {'tree_empty_echild': True, 'guard_exit': rc, 'signals_seen': seen,
          'rescued': rescued, 'timed_out': timed_out, 'errors': errors}
(out/'outer-signal-result.json').write_text(json.dumps(result, sort_keys=True)+'\n')
raise SystemExit(0 if rc == 0 and not seen and not rescued and not timed_out and not errors else 1)
