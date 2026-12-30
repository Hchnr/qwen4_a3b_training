"""Known cooperative per-node GPU locks for the CPU match audit.

Advisory locks are not a scheduler reservation. Lock files are never removed.
The owning process must retain descriptors until its work is fully reaped.
"""
import fcntl
import os
from pathlib import Path
import stat


def lock_paths(root):
    root = Path(root)
    prefixes = ('qwen-flash-next-gpu', 'qwen-qsa-gpu', 'qwen-offset-gpu', 'qwen-overlap-world4-gpu')
    paths = [root / f'{prefix}{index}.lock' for prefix in prefixes for index in range(8)]
    paths += [root / f'{prefix}{a}{b}.lock' for prefix in prefixes[:2]
              for a,b in ((0,1),(2,3),(4,5),(6,7))]
    paths.append(root / 'flash-b759-pin-micro.gpu7.lock')
    paths += [root / f'{prefix}{index}.lock'
              for prefix in ('qwen-selective-gpu','qwen-expert-retain-gpu') for index in range(8)]
    return paths


def acquire_locks(root=Path('/tmp')):
    held = []
    try:
        for path in lock_paths(root):
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            held.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            actual, named = os.fstat(fd), path.lstat()
            if (not stat.S_ISREG(actual.st_mode) or not stat.S_ISREG(named.st_mode)
                    or (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino)):
                raise ValueError('cooperative lock identity mismatch')
        return held
    except BaseException:
        for fd in held:
            os.close(fd)
        raise


def release_locks(held):
    for fd in held:
        os.close(fd)
