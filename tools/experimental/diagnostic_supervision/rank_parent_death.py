"""Bind a traced diagnostic rank to its verified torchrun parent."""
import ctypes
import os
import signal
from pathlib import Path


def _starttime(pid):
    text = Path(f'/proc/{pid}/stat').read_text()
    fields = text[text.rfind(')') + 2:].split()
    if fields[0] == 'Z':
        raise RuntimeError('torchrun parent is a zombie')
    return int(fields[19])


def bind(expected_pid, expected_start):
    if (not isinstance(expected_pid, str) or not expected_pid.isdecimal()
            or not isinstance(expected_start, str) or not expected_start.isdecimal()):
        raise ValueError('verified torchrun PID and starttime are required')
    pid, start = int(expected_pid), int(expected_start)
    if pid <= 1 or start <= 0:
        raise ValueError('invalid torchrun parent identity')
    if os.getppid() != pid or _starttime(pid) != start:
        raise RuntimeError('torchrun parent identity mismatch')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG failed')
    if os.getppid() != pid or _starttime(pid) != start:
        raise RuntimeError('torchrun parent changed during binding')
