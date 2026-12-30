"""Unblock the guard launch mask before replacing this process with torchrun."""
import os
import signal
import sys

if os.environ.get('QWEN_FLASH_TRACE_TORCHRUN_SIGNALS') == '1':
    stat_text = __import__('pathlib').Path('/proc/self/stat').read_text()
    os.environ['GUARD_TORCHRUN_PID'] = str(os.getpid())
    os.environ['GUARD_TORCHRUN_START'] = stat_text[stat_text.rfind(')') + 2:].split()[19]
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP})
os.execv(sys.executable, [sys.executable, '-m', 'torch.distributed.run', *sys.argv[1:]])
