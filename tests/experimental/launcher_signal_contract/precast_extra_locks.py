"""Additional locks for one guarded two-GPU precast collective test.

The nested, original supervisor owns selective/expert-retain locks.  This
outer supervisor holds the other observed cooperative namespaces until its
entire process tree reaches ECHILD.  This is not a scheduler reservation.
"""
import fcntl
import os
from pathlib import Path
import stat

PREFIXES = ('qwen-flash-next-gpu', 'qwen-qsa-gpu', 'qwen-offset-gpu', 'qwen-overlap-world4-gpu')


def paths(root, devices):
    if tuple(sorted(devices)) != (2, 3):
        raise ValueError('this fixed test covers only physical GPUs 2 and 3')
    root = Path(root)
    return ([root / f'{prefix}{index}.lock' for prefix in PREFIXES for index in (2, 3)]
            + [root / 'qwen-flash-next-gpu23.lock', root / 'qwen-qsa-gpu23.lock'])


def acquire(root, devices):
    held = []
    try:
        for path in paths(root, devices):
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            held.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return held
    except BaseException:
        for fd in held:
            os.close(fd)
        raise


def verify(root, devices, held):
    expected = paths(root, devices)
    if len(held) != len(expected) or len(set(held)) != len(held):
        raise ValueError('invalid extra lock descriptors')
    for fd, path in zip(held, expected):
        if fd < 3:
            raise ValueError('invalid extra lock descriptor')
        actual, named = os.fstat(fd), path.lstat()
        if (not stat.S_ISREG(actual.st_mode) or not stat.S_ISREG(named.st_mode)
                or (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino)
                or not os.get_inheritable(fd)):
            raise ValueError('extra lock identity or inheritance differs')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
