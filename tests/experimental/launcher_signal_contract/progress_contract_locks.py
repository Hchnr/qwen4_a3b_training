"""All known node GPU lock namespaces, held until the subreaper sees ECHILD."""
import fcntl
import os
from pathlib import Path
import stat
from world16_extra_locks import paths as extra_paths


def paths(root, devices):
    devices = tuple(sorted(devices))
    return extra_paths(root, devices) + [Path(root) / f'{prefix}{index}.lock'
        for prefix in ('qwen-selective-gpu', 'qwen-expert-retain-gpu') for index in devices]


def acquire(root, devices):
    held=[]
    try:
        for path in paths(root, devices):
            fd=os.open(path,os.O_RDWR|os.O_CREAT|os.O_CLOEXEC|os.O_NOFOLLOW,0o600)
            held.append(fd)
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return held
    except BaseException:
        for fd in held: os.close(fd)
        raise


def verify(root, devices, held):
    expected=paths(root, devices)
    if len(held)!=len(expected) or len(set(held))!=len(held):
        raise ValueError('invalid full GPU lock set')
    for path,fd in zip(expected,held):
        actual,named=os.fstat(fd),path.lstat()
        if (fd<3 or not stat.S_ISREG(actual.st_mode) or not stat.S_ISREG(named.st_mode)
                or (actual.st_dev,actual.st_ino)!=(named.st_dev,named.st_ino)
                or not os.get_inheritable(fd)):
            raise ValueError('invalid GPU lock identity')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
