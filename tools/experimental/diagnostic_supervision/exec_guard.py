"""Bind guard to outer parent, then replace this process with runtime_guard."""
import ctypes, os, signal, sys
expected = int(os.environ.pop('QWEN_FLASH_OUTER_PID'))
if expected <= 1 or os.getppid() != expected:
    raise SystemExit('outer parent mismatch')
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG')
if os.getppid() != expected:
    raise SystemExit('outer parent disappeared')
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP})
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
