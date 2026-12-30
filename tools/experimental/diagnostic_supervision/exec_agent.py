"""Unblock the guard launch mask before replacing this process with torchrun."""
import os
import signal
import sys

signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT})
os.execv(sys.executable, [sys.executable, '-m', 'torch.distributed.run', *sys.argv[1:]])
