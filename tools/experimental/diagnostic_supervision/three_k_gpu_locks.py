"""Hold the existing cooperative GPU lock families for the node launcher."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat

PREFIXES = ('qwen-selective-gpu', 'qwen-expert-retain-gpu')


@contextmanager
def hold(root=Path('/tmp')):
    root = Path(root)
    held = []
    try:
        for prefix in PREFIXES:
            for index in range(8):
                path = root / f'{prefix}{index}.lock'
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
                held.append(fd)
                actual, named = os.fstat(fd), path.lstat()
                if (not stat.S_ISREG(actual.st_mode) or not stat.S_ISREG(named.st_mode)
                        or (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino)):
                    raise ValueError('GPU lock identity rejected')
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        for fd in reversed(held):
            os.close(fd)
