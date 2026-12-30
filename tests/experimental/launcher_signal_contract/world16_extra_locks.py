"""Known cooperative GPU locks in addition to the unchanged inner supervisor.

These are advisory flock namespaces, not a scheduler reservation. Never include
qwen-selective-gpu or qwen-expert-retain-gpu: the inner supervisor owns those.
"""
import fcntl
import os
from pathlib import Path
import stat

PREFIXES = ('qwen-flash-next-gpu', 'qwen-qsa-gpu', 'qwen-offset-gpu', 'qwen-overlap-world4-gpu')
PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7))


def paths(root, devices):
    devices = tuple(sorted(devices))
    if devices not in (tuple(range(8)), (2, 3)):
        raise ValueError('supported devices are all eight production GPUs or isolated test GPUs 2,3')
    root = Path(root)
    result = [root / f'{prefix}{index}.lock' for prefix in PREFIXES for index in devices]
    result += [root / f'{prefix}{a}{b}.lock' for prefix in PREFIXES[:2]
               for a, b in PAIRS if a in devices or b in devices]
    if 7 in devices:
        result.append(root / 'flash-b759-pin-micro.gpu7.lock')
    return result


def acquire(root, devices):
    held = []
    try:
        for path in paths(root, devices):
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            held.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return held
    except BaseException:
        for fd in held: os.close(fd)
        raise


def verify(root, devices, held):
    expected = paths(root, devices)
    if len(held) != len(expected) or len(set(held)) != len(held):
        raise ValueError('invalid extra lock descriptions')
    for fd, path in zip(held, expected):
        if fd < 3: raise ValueError('invalid lock descriptor')
        actual, named = os.fstat(fd), path.lstat()
        if (not stat.S_ISREG(actual.st_mode) or not stat.S_ISREG(named.st_mode)
                or (actual.st_dev, actual.st_ino) != (named.st_dev, named.st_ino)
                or not os.get_inheritable(fd)):
            raise ValueError('lock identity or inheritance differs')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
